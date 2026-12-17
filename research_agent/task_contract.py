"""Versioned task requirements shared by study, generation and execution."""

import hashlib
import json
import os
from pathlib import Path

from .discovery import write_json


def validate_contract(plan: dict) -> None:
    contract = plan.get('execution_contract')
    if contract is None:
        return
    if not isinstance(contract, dict) or contract.get('version') != 1:
        raise ValueError('Unsupported execution_contract version')
    for key in ('input_modalities', 'auxiliary_inputs'):
        if not isinstance(contract.get(key), list) or any(not isinstance(x, str) or not x.strip() for x in contract[key]):
            raise ValueError('Invalid execution_contract ' + key)
    if not contract['input_modalities'] or not isinstance(contract.get('dataset'), str) or not contract['dataset'].strip():
        raise ValueError('Task dataset and input modalities are required')
    if 'num_classes' in contract and (type(contract['num_classes']) is not int or not 2 <= contract['num_classes'] <= 256):
        raise ValueError('num_classes must be 2..256')
    if 'output_structure' in contract and contract['output_structure'] not in {'tensor','tuple','dict'}:
        raise ValueError('Invalid output_structure')
    if contract.get('validation_goal') not in {'interface', 'engineering', 'ablation', 'reproduction'}:
        raise ValueError('Invalid validation_goal')


def preparation(plan: dict, settings: dict, attempt: Path) -> list[dict]:
    validate_contract(plan)
    contract = plan.get('execution_contract')
    if contract is None:
        write_json(attempt / 'preparation.json', {'compatibility': 'legacy_unstructured_plan', 'gaps': []})
        return []
    # Existing runners consume paired RGB LEVIR tiles. Configuration cannot manufacture a new capability.
    gaps = []
    if {x.lower() for x in contract['input_modalities']} != {'rgb'}:
        gaps.append({'type': 'input_adapter_required', 'required': contract['input_modalities']})
    if contract['auxiliary_inputs']:
        gaps.append({'type': 'auxiliary_input_adapter_required', 'required': contract['auxiliary_inputs']})
    if contract['dataset'].lower().replace('_', '-').replace(' ', '') not in {'levir-cd', 'levircd'}:
        gaps.append({'type': 'dataset_runner_required', 'required': contract['dataset']})
    if contract.get('num_classes', 2) != 2 or contract.get('output_structure', 'tensor') == 'dict' or len(contract.get('output_heads', [])) > 1:
        gaps.append({'type':'output_adapter_required','required':{'num_classes':contract.get('num_classes'),'heads':contract.get('output_heads'),'structure':contract.get('output_structure')}})
    if contract['validation_goal'] in {'ablation', 'reproduction'}:
        gaps.append({'type': 'experiment_protocol_required', 'required': contract['validation_goal']})
    write_json(attempt / 'preparation.json', {'contract': contract, 'gaps': gaps,
               'core_policy': 'preserve_required_modalities_and_author_method',
               'next_action': 'prepare_missing_adapters_and_resources' if gaps else 'adapt_candidate'})
    return gaps


def input_fingerprint(settings: dict, plan: dict) -> dict:
    """Hash contents rather than just paths/counts; absence is part of the input identity."""
    def digest(path: Path) -> str:
        value = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                value.update(block)
        return value.hexdigest()
    env = {key: os.environ[key] for key in ('OPENCD_DATA_ROOT', 'OPENCD_FEATURE_WEIGHTS', 'TORCH_HOME', 'CUDA_VISIBLE_DEVICES') if key in os.environ}
    env.update(settings.get('env', {}))
    files = []
    for key in ('OPENCD_DATA_ROOT', 'OPENCD_FEATURE_WEIGHTS'):
        if not env.get(key):
            continue
        root = Path(env[key]).resolve(strict=True)
        paths = sorted(p for p in root.rglob('*') if p.is_file()) if root.is_dir() else [root]
        files.append({'role': key, 'root': str(root), 'files': [
            {'path': str(p.relative_to(root)) if root.is_dir() else p.name, 'sha256': digest(p)} for p in paths]})
    runtime = Path(settings['runtime']).resolve(strict=True) if settings.get('runtime') else None
    return {'version': 1, 'assets': files, 'runtime_sha256': digest(runtime) if runtime else None,
            'execution_contract': plan.get('execution_contract'),
            'environment_sha256': hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()}


def require_same_inputs(attempt: Path, settings: dict, expected: str | None) -> None:
    if expected is None:
        return
    path = attempt / 'execution-inputs.json'
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Execution input manifest missing or changed')
    plan = json.loads((attempt / 'source-study.json').read_text(encoding='utf-8'))
    if json.loads(path.read_text(encoding='utf-8')) != input_fingerprint(settings, plan):
        raise ValueError('Current data, assets, runtime or task contract differ from validated inputs')
