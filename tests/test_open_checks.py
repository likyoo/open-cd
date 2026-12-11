"""Offline acceptance regressions using real declarations and verifier receipts."""

import json
from types import SimpleNamespace

import pytest

from research_agent.discovery import write_json
from research_agent.open_checks import close_check, initialize_checks, require_closed_checks, validate_checks
from research_agent.paper_collection import validate
from research_agent.paper_experiment import digest
from research_agent.paper_reuse import validate_delivery
from research_agent.source_study import validate_source_report


def setup_attempt(path, required=True):
    check = dict(id='alignment', type='dataset_alignment', required=required, resolve_at='adaptation',
                 description='Compare sample ids', expected_evidence='Complete bijective sample mapping')
    plan = dict(decision='implement', open_checks=[check], blockers=[], scope_notes=['Other datasets excluded'])
    write_json(path / 'source-study.json', plan)
    initialize_checks(path)
    return plan


def passing_receipt(path, hashes):
    report = path / 'alignment.json'
    write_json(report, dict(check_id='alignment', passed=True, source_hashes=hashes,
                            source_study_sha256=digest(path / 'source-study.json')))
    return report


def test_closure_requires_bound_unchanged_evidence(tmp_path):
    setup_attempt(tmp_path)
    hashes = {'model.py': 'candidate-hash'}
    with pytest.raises(ValueError, match='remains open'):
        require_closed_checks(tmp_path, hashes)
    report = passing_receipt(tmp_path, hashes)
    close_check(tmp_path, 'alignment', report, hashes)
    require_closed_checks(tmp_path, hashes)
    with pytest.raises(ValueError, match='candidate'):
        require_closed_checks(tmp_path, {'model.py': 'changed-candidate'})
    report.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='changed'):
        require_closed_checks(tmp_path, hashes)


def test_missing_forged_or_incomplete_ledger_fails_closed(tmp_path):
    plan = setup_attempt(tmp_path)
    ledger_path = tmp_path / 'open-checks.json'
    ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
    ledger['checks']['alignment'] = {'status': 'closed', 'evidence': []}
    write_json(ledger_path, ledger)
    with pytest.raises(ValueError, match='no evidence'):
        require_closed_checks(tmp_path, {})
    ledger['checks'] = {}
    write_json(ledger_path, ledger)
    with pytest.raises(ValueError, match='does not match'):
        require_closed_checks(tmp_path, {})
    ledger_path.unlink()
    with pytest.raises(ValueError, match='missing'):
        require_closed_checks(tmp_path, {})
    initialize_checks(tmp_path)
    plan['open_checks'][0]['description'] = 'Changed requirement'
    write_json(tmp_path / 'source-study.json', plan)
    with pytest.raises(ValueError, match='does not match'):
        require_closed_checks(tmp_path, {})
    with pytest.raises(ValueError, match='changed'):
        initialize_checks(tmp_path)


def test_reject_failed_wrong_check_or_external_receipt(tmp_path):
    setup_attempt(tmp_path)
    report = passing_receipt(tmp_path, {})
    original = json.loads(report.read_text(encoding='utf-8'))
    for change in ({'passed': False}, {'check_id': 'other'}, {'source_study_sha256': 'old'}):
        write_json(report, original | change)
        with pytest.raises(ValueError, match='receipt'):
            close_check(tmp_path, 'alignment', report, {})
    outside = tmp_path.parent / (tmp_path.name + '-outside.json')
    write_json(outside, original)
    with pytest.raises(ValueError):
        close_check(tmp_path, 'alignment', outside, {})


def test_collection_and_reuse_reject_open_required_check_before_other_work(tmp_path):
    setup_attempt(tmp_path)
    write_json(tmp_path / 'workflow.json', {'status': 'awaiting_collection_review'})
    write_json(tmp_path / 'delivery.json', {'status': 'awaiting_collection_review', 'source_hashes': {}})
    with pytest.raises(ValueError, match='remains open'):
        validate(SimpleNamespace(artifact_root=tmp_path), tmp_path)
    with pytest.raises(ValueError, match='remains open'):
        validate_delivery(tmp_path, {'source_hashes': {}}, {}, tmp_path, {})


def test_optional_open_checks_and_legacy_without_declarations(tmp_path):
    require_closed_checks(tmp_path, {})
    setup_attempt(tmp_path, required=False)
    require_closed_checks(tmp_path, {})


def test_delivery_binding_rejects_deleted_or_changed_declarations(tmp_path):
    setup_attempt(tmp_path)
    hashes = {}
    close_check(tmp_path, 'alignment', passing_receipt(tmp_path, hashes), hashes)
    proof = {'status': 'awaiting_collection_review', 'source_hashes': hashes,
             'source_study_sha256': digest(tmp_path / 'source-study.json')}
    write_json(tmp_path / 'workflow.json', {'status': proof['status']})
    write_json(tmp_path / 'delivery.json', proof)
    for name in ('source-study.json', 'open-checks.json'):
        (tmp_path / name).unlink()
    with pytest.raises(ValueError, match='missing or changed'):
        validate(SimpleNamespace(artifact_root=tmp_path), tmp_path)
    with pytest.raises(ValueError, match='missing or changed'):
        validate_delivery(tmp_path, proof, {}, tmp_path, {})


@pytest.mark.parametrize(('change',), [({'required': 'true'},), ({'resolve_at': 'later'},), ({'id': ''},)])
def test_contract_rejects_invalid_declaration(tmp_path, change):
    plan = setup_attempt(tmp_path)
    plan['open_checks'][0].update(change)
    with pytest.raises(ValueError):
        validate_checks(plan)


def test_source_allows_deferred_runtime_checks_but_not_entry_blockers(tmp_path):
    plan = setup_attempt(tmp_path)
    source = 'class Selector: pass'
    plan.update({key: key + ': source-backed adaptation with matched experimental controls.'
                 for key in ('mechanism', 'adapter', 'protocol', 'control')})
    plan.update(reason='Attempt isolated validation', evidence=[{'path': 'selector.py', 'quote': source}])
    validate_source_report(plan, {'selector.py': source})
    with pytest.raises(ValueError, match='blockers'):
        validate_source_report(plan | {'blockers': [{'type': 'source_missing', 'description': 'No core source'}]},
                               {'selector.py': source})
    plan['open_checks'].append(plan['open_checks'][0].copy())
    with pytest.raises(ValueError, match='Duplicate'):
        validate_checks(plan)
