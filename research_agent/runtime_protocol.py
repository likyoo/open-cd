"""Versioned interface for generated data/input/output adapters; no method-specific defaults."""

import ast
import hashlib
import json
from pathlib import Path


def validate_runtime_protocol(protocol: dict, sources: dict, files: dict) -> None:
    if not isinstance(protocol, dict) or protocol.get('version') != 1:
        raise ValueError('runtime_protocol.version must be 1')
    binding = protocol.get('author', {})
    path, separator, symbol = str(binding.get('key', '')).partition('@')
    if not separator or path not in sources or not symbol.isidentifier():
        raise ValueError('Bind a pinned author entry path@symbol')
    definitions = {n.name for n in ast.parse(sources[path]).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    if symbol not in definitions or not isinstance(binding.get('kwargs'), dict):
        raise ValueError('Author constructor is absent or kwargs not explicit')
    if not isinstance(binding.get('network_path'), str) or any(not p.isidentifier() or p.startswith('_') for p in binding['network_path'].split('.')):
        raise ValueError('Explicit native author-network attribute path required')
    adapter = protocol.get('reference_adapter')
    modules=protocol.get('data_modules')
    if not isinstance(modules,list) or not modules or any(m not in files or not m.endswith('.py') or '/' in m for m in modules):
        raise ValueError('Declare separate local data/preprocessor modules for CPU data probes')
    if not isinstance(protocol.get('dataset_type'),str) or not all(p.isidentifier() for p in protocol['dataset_type'].split('.')):
        raise ValueError('Declare the generated native dataset type')
    if not isinstance(protocol.get('splits'),dict) or set(protocol['splits'])!={'train','val','test'}:
        raise ValueError('Source-evidenced train/val/test sample roots or manifests required')
    if adapter not in files or adapter in {'candidate.py','control.py'}:
        raise ValueError('Reference adapter must be a separate candidate module')
    tree = ast.parse(files[adapter])
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if not {'inputs','predictions','targets','training_inputs','loss'} <= names:
        raise ValueError('Reference adapter requires inputs/predictions/targets/training_inputs/loss functions')
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or '').split('.')[0] in {'opencd','mmseg','mmengine','projects'}:
            raise ValueError('Reference data/prediction adapter cannot depend on native Open-CD path')
        if isinstance(node, ast.Import) and any(a.name.split('.')[0] in {'opencd','mmseg','mmengine','projects'} for a in node.names):
            raise ValueError('Reference adapter cannot import native model')
    heads = protocol.get('heads')
    if not isinstance(heads, list) or not heads or len(heads) > 8:
        raise ValueError('Provide 1..8 named evaluation heads')
    seen = set()
    for head in heads:
        if not isinstance(head, dict) or not str(head.get('name','')).isidentifier() or head['name'] in seen:
            raise ValueError('Unique evaluation head names required')
        seen.add(head['name'])
        if type(head.get('classes')) is not int or not 2 <= head['classes'] <= 256:
            raise ValueError('Each head requires 2..256 classes')
        for key in ('native_prediction','native_target','native_scores'):
            if not str(head.get(key,'')).isidentifier() or head[key].startswith('_'):
                raise ValueError('Explicit native prediction and ground-truth fields required')
    evidence = protocol.get('evidence', {})
    for key in ('constructor','inputs','outputs','labels','loss'):
        ref = evidence.get(key, {})
        if not isinstance(ref.get('quote'), str) or len(ref['quote'].strip()) < 12 or ref['quote'] not in sources.get(ref.get('path'), ''):
            raise ValueError('Exact pinned source evidence required for '+key)


def tensor_at(value, path: list):
    """Resolve explicit dictionary/tuple output paths without assuming a tensor return."""
    for key in path:
        if not isinstance(key, (int, str)) or isinstance(key, bool):
            raise ValueError('Output paths use only literal keys/indices')
        value = value[key]
    return value


def fingerprint_files(directory: Path, names: list[str]) -> dict:
    return {name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in names}


def verify_adapter_receipt(receipt: dict, contract: dict, source_hashes: dict, inputs_hash: str, tool_hash: str) -> bool:
    return (receipt.get('version') == 1 and receipt.get('passed') is True
            and receipt.get('execution_contract') == contract and receipt.get('source_hashes') == source_hashes
            and receipt.get('inputs_sha256') == inputs_hash and receipt.get('verifier_sha256') == tool_hash
            and receipt.get('scope') == 'adapter_interface_only_not_acceptance'
            and bool(receipt.get('dataset_counts')) and all(type(n) is int and n > 0 for n in receipt['dataset_counts'].values()))
