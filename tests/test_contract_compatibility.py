"""Real-file regressions for contracts, author identity, input drift and staged execution."""

import ast
import hashlib
import json
import os
from pathlib import Path

import pytest

from research_agent.author_loss import extract_loss
from research_agent.binding_guard import verify_binding_imports
from research_agent.discovery import write_json
from research_agent.paper_harness import apply_repair
from research_agent.selector_adapter import frozen_selection
from research_agent.task_contract import input_fingerprint, preparation, require_same_inputs


def test_loss_dependency_closure_preserves_function_and_rejects_io():
    source = 'import math\nEPS=0.5\ndef helper(x):\n    return math.sqrt(x)+EPS\ndef loss(x,y):\n    return helper(x)-y\nraise RuntimeError("unrelated top-level code")\n'
    extracted = extract_loss(source, 'loss')
    namespace = {}
    exec(compile(extracted, 'loss.py', 'exec'), namespace)
    assert namespace['loss'](4, 1) == 1.5 and 'raise RuntimeError' not in extracted
    for bad in ['def loss(x,y):\n    return open(x).read()', 'def loss(x,y):\n    return unavailable(x)',
                'def loss(x,y):\n    return loss(x,y)']:
        with pytest.raises(ValueError):
            extract_loss(bad, 'loss')


def test_multimodal_contract_creates_preparation_not_rgb_substitute(tmp_path):
    contract = dict(version=1, dataset='LSMD', input_modalities=['rgb', 'nir'],
                    auxiliary_inputs=['mask_A', 'mask_B'], validation_goal='engineering')
    assert {g['type'] for g in preparation({'execution_contract': contract}, {}, tmp_path)} == {
        'input_adapter_required', 'auxiliary_input_adapter_required', 'dataset_runner_required'}
    contract.update(dataset='LEVIR-CD', input_modalities=['rgb'], auxiliary_inputs=[])
    assert preparation({'execution_contract': contract}, {}, tmp_path) == []
    assert preparation({}, {}, tmp_path) == []
    assert json.loads((tmp_path / 'preparation.json').read_text())['compatibility'] == 'legacy_unstructured_plan'


def test_repair_cannot_swap_prune_for_grow_or_reassign_algorithm(tmp_path):
    project = tmp_path / 'projects' / 'paper'
    project.mkdir(parents=True)
    original = 'from .core import Prune as AuthorSelector\nfrom .data import Dataset as AuthorDataset\nVALUE=1\n'
    (project / 'selection.py').write_text(original)
    (project / 'core.py').write_text('class Prune: pass\nclass Grow: pass\n')
    candidate = {'directory': 'projects/paper', 'files': ['selection.py', 'core.py'],
                 'verified_author_files': {'core.py': 'pinned'},
                 'author_binding': {'class_path': 'core.py', 'class_name': 'Prune',
                                    'dataset_path': 'data.py', 'dataset_class': 'Dataset'}}
    verify_binding_imports(candidate, {'selection.py': original})
    with pytest.raises(ValueError, match='pinned binding'):
        apply_repair(tmp_path, candidate, {'reason': 'Swap algorithm', 'changes': {
            'selection.py': original.replace('Prune as AuthorSelector', 'Grow as AuthorSelector')}}, tmp_path)
    assert (project / 'selection.py').read_text() == original
    with pytest.raises(ValueError, match='reassigned'):
        verify_binding_imports(candidate, {'selection.py': original + 'AuthorSelector = None\n'})


def test_frozen_selection_is_consumed_once_and_rejects_input_drift(tmp_path):
    old = os.environ.get('OPENCD_SELECTION_FILE')
    os.environ['OPENCD_SELECTION_FILE'] = str(tmp_path / 'selection.json')
    try:
        assert frozen_selection({'ids': ['a', 'b']}, lambda: [1]) == [1]
        assert frozen_selection({'ids': ['a', 'b']}, lambda: [0]) == [1]
        with pytest.raises(ValueError, match='different inputs'):
            frozen_selection({'ids': ['b', 'a']}, lambda: [0])
    finally:
        if old is None:
            os.environ.pop('OPENCD_SELECTION_FILE', None)
        else:
            os.environ['OPENCD_SELECTION_FILE'] = old


def test_same_counts_different_data_and_runtime_invalidate_reuse(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    sample = data / 'one.png'
    sample.write_bytes(b'original')
    runtime = tmp_path / 'runtime.json'
    runtime.write_text('{}')
    settings = {'env': {'OPENCD_DATA_ROOT': str(data)}, 'runtime': str(runtime)}
    write_json(tmp_path / 'source-study.json', {})
    path = tmp_path / 'execution-inputs.json'
    write_json(path, input_fingerprint(settings, {}))
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    require_same_inputs(tmp_path, settings, expected)
    sample.write_bytes(b'modified')
    with pytest.raises(ValueError, match='differ'):
        require_same_inputs(tmp_path, settings, expected)
    sample.write_bytes(b'original')
    runtime.write_text('{"different":true}')
    with pytest.raises(ValueError, match='differ'):
        require_same_inputs(tmp_path, settings, expected)
    require_same_inputs(tmp_path, settings, None)  # Explicit legacy compatibility.


def test_generated_sources_and_verifier_are_syntax_valid():
    root = Path(__file__).resolve().parents[1] / 'research_agent'
    for name in ('pair_adapter.py', 'selector_adapter.py', 'training_verifier.py', 'official_runner.py'):
        ast.parse((root / name).read_text(encoding='utf-8'))
