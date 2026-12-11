"""Held-out interface fixtures; real local files, no model/network/GPU calls."""

import json
import os
from pathlib import Path

import pytest

from research_agent.discovery import write_json
from research_agent.experience.hooks import advice
from research_agent.evaluation import summarize
from research_agent.open_checks import initialize_checks, require_closed_checks, resolve_alignment_checks
from research_agent.paper_experiment import LEVIR_SPLITS
from research_agent.paper_feasibility import discovery_status, pdf_repository_links
from research_agent.paper_harness import apply_repair
from research_agent.selector_adapter import generate_selector, registry_binding, sample_mapping


@pytest.mark.parametrize(('factory', 'function'), [
    ('lambda: Alias(alpha=0.3)', ''),
    ('build', 'def build():\n    return Alias(alpha=0.3)\n'),
    ('Alias', ''),
])
def test_source_bound_unseen_factory_shapes(factory, function):
    sources = {'datasets/__init__.py': 'from .paired import LEVIRCDDataset',
               'pruners/__init__.py': 'from .picker import Pick as Alias\n' + function +
               'REGISTRY = {"levir-new": {"factory": ' + factory + '}}'}
    result = registry_binding({'registry_path': 'pruners/__init__.py', 'key': 'levir-new'}, sources)
    assert result['class_name'] == 'Pick' and result['class_path'] == 'pruners/picker.py'
    assert result['kwargs'] == ({} if factory == 'Alias' else {'alpha': 0.3})
    sources['pruners/__init__.py'] = 'from .picker import Pick as Alias\ndef build():\n    do_something()\n    return Alias(alpha=0.3)\nREGISTRY={"levir-new":{"factory":build}}'
    assert registry_binding({'registry_path': 'pruners/__init__.py', 'key': 'levir-new'}, sources) is None


def test_generate_selector_without_model_calls_and_preserve_core(tmp_path):
    attempt, checkout = tmp_path / 'attempt', tmp_path / 'checkout'
    attempt.mkdir()
    sources = {'datasets/__init__.py': 'from .paired import LEVIRCDDataset',
               'datasets/paired.py': 'class LEVIRCDDataset:\n    pass\n',
               'pruners/__init__.py': 'from .picker import Pick\ndef build():\n    return Pick(alpha=0.3)\nREGISTRY={"levir-new":{"factory":build}}',
               'pruners/picker.py': 'class Pick:\n    def select(self, dataset):\n        return [1, 0]\n'}
    write_json(attempt / 'source-excerpts.json', sources)
    plan = dict(mechanism='data selection with full pool', adapter='Use levir-new', paper={}, repo='lab/new', commit='a' * 40)
    result = generate_selector(plan, checkout, attempt, 'unseen', {})
    project = checkout / result['directory']
    assert (project / 'picker.py').read_text(encoding='utf-8') == sources['pruners/picker.py']
    generated = (project / 'selection.py').read_text(encoding='utf-8')
    compile(generated, 'selection.py', 'exec')
    assert 'mapping[int(i)]' in generated and 'OPENCD_ALIGNMENT_REPORT' in generated
    assert sample_mapping(['z.png', 'a.png'], ['a.png', 'z.png']) == [1, 0]
    for left, right in [(['a.png', 'a.jpg'], ['a.png', 'b.png']), (['a.png'], ['b.png'])]:
        with pytest.raises(ValueError):
            sample_mapping(left, right)


def test_config_binding_repair_and_negative_core_budget_cases(tmp_path):
    project = tmp_path / 'projects' / 'unseen'
    project.mkdir(parents=True)
    files = {'core.py': 'VALUE = 1\n', 'adapter.py': 'import core\n',
             'candidate.py': "custom_imports=dict(imports=['projects.unseen.missing'],allow_failed_imports=False)\ntrain_cfg=dict(max_epochs=1)\n"}
    for name, text in files.items():
        (project / name).write_text(text, encoding='utf-8')
    candidate = dict(directory='projects/unseen', files=list(files), verified_author_files={'core.py': 'receipt'})
    corrected = files['candidate.py'].replace('unseen.missing', 'unseen.adapter')
    result = apply_repair(tmp_path, candidate, {'reason': 'Bind existing adapter', 'changes': {'candidate.py': corrected}}, tmp_path)
    assert result['source_hashes']['candidate.py'] and (project / 'core.py').read_text() == files['core.py']
    for changes in ({'core.py': 'VALUE=2'}, {'candidate.py': corrected.replace('max_epochs=1', 'max_epochs=2')},
                    {'candidate.py': corrected.replace('allow_failed_imports=False', 'allow_failed_imports=True')},
                    {'candidate.py': corrected.replace('projects.unseen.adapter', 'external.package')}):
        with pytest.raises(ValueError):
            apply_repair(tmp_path, result, {'reason': 'Unsafe change', 'changes': changes}, tmp_path)


def test_full_pool_runtime_alignment_closes_and_raw_tampering_reopens_gate(tmp_path):
    plan = dict(decision='implement', open_checks=[dict(id='samples', type='dataset_alignment', required=True,
                resolve_at='adaptation', description='Full-pool bijection', expected_evidence='All sample ids')])
    write_json(tmp_path / 'source-study.json', plan)
    initialize_checks(tmp_path)
    count = LEVIR_SPLITS['train']
    ids = [str(i) for i in range(count)]
    raw = tmp_path / 'sample-alignment.json'
    write_json(raw, dict(author_ids=ids[::-1], target_ids=ids, mapping=list(range(count))[::-1]))
    report = dict(engineering_validation='passed', training_pool=count, alignment_reports=[str(raw)], source_hashes={})
    resolve_alignment_checks(tmp_path, report)
    require_closed_checks(tmp_path, {})
    raw.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='artifact changed'):
        require_closed_checks(tmp_path, {})


def test_pdf_link_extraction_and_discovery_failure_categories():
    pdf = Path(__file__).parent / 'test_data' / 'repository-links.pdf'
    assert pdf_repository_links(pdf.read_bytes()) == {'unseen-lab/new-selector'}
    assert discovery_status(set(), [{'status': 'network_error'}]) == 'network_error'
    assert discovery_status(set(), [{'status': 'extraction_error'}]) == 'extraction_error'
    assert discovery_status(set(), [{'status': 'read'}]) == 'not_found'
    assert discovery_status({'a/b', 'c/d'}, []) == 'ambiguous'
    with pytest.raises(ValueError):
        pdf_repository_links(b'not a PDF')


def test_experience_diagnostics_without_model_calls(tmp_path):
    previous = {key: os.environ.get(key) for key in ('OPENCD_EXPERIENCE_ROOT', 'OPENCD_EXPERIENCE_ENV')}
    try:
        os.environ['OPENCD_EXPERIENCE_ROOT'] = str(tmp_path / 'library')
        os.environ['OPENCD_EXPERIENCE_ENV'] = json.dumps({'runtime': 'offline'})
        attempt = tmp_path / 'attempt'
        attempt.mkdir()
        assert advice('source_study', attempt) == ''
        diagnostic = json.loads((attempt / 'experience-query-source_study.json').read_text())
        assert diagnostic['status'] == 'no_match' and diagnostic['guidance_chars'] == 0
        os.environ['OPENCD_EXPERIENCE_ENV'] = 'invalid-json'
        assert advice('source_study', attempt) == ''
        assert json.loads((attempt / 'experience-query-source_study.json').read_text())['status'] == 'configuration_error'
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_evaluation_separates_reuse_and_missing_attempts(tmp_path):
    executed = tmp_path / 'executed'
    executed.mkdir()
    write_json(executed / 'selected.json', {'paper': {'paper_id': '2401.01234', 'version': 1}})
    write_json(executed / 'workflow.json', {'status': 'awaiting_collection_review', 'reused_from': 'prior'})
    manifest = [{'group': 'B', 'paper': '2401.01234v1', 'attempt': str(executed)},
                {'group': 'C', 'paper': '2401.56789v1', 'attempt': str(tmp_path / 'not-started')}]
    report = summarize(manifest)
    assert report['groups']['B']['history_policy_violations'] == 1
    assert report['groups']['C']['observations'] == {'not_run': 1}
    assert report['rows'][0]['acceptance'] == 'not_verified'
    with pytest.raises(ValueError, match='twice'):
        summarize([manifest[0], manifest[0]])
