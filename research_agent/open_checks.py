"""Persist deferred checks and gate acceptance on bound verifier receipts."""

import json
from pathlib import Path

from .discovery import write_json
from .paper_experiment import digest


def validate_checks(plan: dict) -> None:
    if plan.get('check_contract_version') == 1 and any(key not in plan for key in ('open_checks', 'blockers', 'scope_notes')):
        raise ValueError('Incomplete check contract')
    checks = plan.get('open_checks', [])
    if not isinstance(checks, list):
        raise ValueError('open_checks must be a list')
    identifiers = set()
    for check in checks:
        if (not isinstance(check, dict)
            or any(not isinstance(check.get(key), str) or not check[key].strip()
                   for key in ('id', 'type', 'description', 'expected_evidence'))
            or type(check.get('required')) is not bool
            or check.get('resolve_at') not in {'adaptation', 'assets', 'experiment', 'training', 'validation'}):
            raise ValueError('Invalid open_checks declaration')
        if check['id'] in identifiers:
            raise ValueError('Duplicate open_checks id')
        identifiers.add(check['id'])
    blockers = plan.get('blockers', [])
    if (not isinstance(blockers, list) or any(
        not isinstance(item, dict) or any(not isinstance(item.get(key), str) or not item[key].strip()
                                         for key in ('type', 'description')) for item in blockers)):
        raise ValueError('blockers require type and description')
    if plan.get('decision') == 'implement' and blockers:
        raise ValueError('implement cannot have unresolved blockers')
    if not isinstance(plan.get('scope_notes', []), list) or any(
        not isinstance(item, str) for item in plan.get('scope_notes', [])):
        raise ValueError('scope_notes must be a list of strings')


def initialize_checks(attempt: Path) -> dict:
    plan_path = attempt / 'source-study.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    validate_checks(plan)
    ledger = {'source_study_sha256': digest(plan_path),
              'checks': {item['id']: {'status': 'open', 'evidence': []} for item in plan.get('open_checks', [])}}
    path = attempt / 'open-checks.json'
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if saved['source_study_sha256'] != ledger['source_study_sha256'] or saved['checks'].keys() != ledger['checks'].keys():
            raise ValueError('Check declarations changed within attempt')
        return saved
    write_json(path, ledger)
    return ledger


def _receipt(attempt: Path, reference: dict, check_id: str, plan_hash: str, hashes: dict) -> None:
    path = (attempt / reference['path']).resolve(strict=True)
    if not path.is_relative_to(attempt.resolve()) or digest(path) != reference['sha256']:
        raise ValueError('Check evidence outside attempt or changed')
    receipt = json.loads(path.read_text(encoding='utf-8'))
    for artifact in receipt.get('artifacts', []):
        raw = (attempt / artifact['path']).resolve(strict=True)
        if not raw.is_relative_to(attempt.resolve()) or digest(raw) != artifact['sha256']:
            raise ValueError('Raw check artifact changed or outside attempt')
    if (receipt.get('check_id') != check_id or receipt.get('passed') is not True
        or receipt.get('source_study_sha256') != plan_hash or receipt.get('source_hashes') != hashes):
        raise ValueError('Check receipt does not verify this check, plan and candidate')


def close_check(attempt: Path, check_id: str, receipt: Path, hashes: dict) -> None:
    """Called by the responsible verifier only after it has written a passing receipt."""
    ledger = initialize_checks(attempt)
    if check_id not in ledger['checks']:
        raise ValueError('Unknown check id')
    reference = {'path': receipt.resolve().relative_to(attempt.resolve()).as_posix(), 'sha256': digest(receipt)}
    _receipt(attempt, reference, check_id, ledger['source_study_sha256'], hashes)
    ledger['checks'][check_id] = {'status': 'closed', 'evidence': [reference]}
    write_json(attempt / 'open-checks.json', ledger)


def require_closed_checks(attempt: Path, hashes: dict, expected_plan_hash: str | None = None) -> None:
    plan_path = attempt / 'source-study.json'
    path = attempt / 'open-checks.json'
    if expected_plan_hash is not None and (not plan_path.is_file() or digest(plan_path) != expected_plan_hash):
        raise ValueError('Delivered source-study declaration missing or changed')
    if not plan_path.exists():
        if path.exists():
            raise ValueError('Check ledger has no source-study declaration')
        return  # Historical deliveries before the check contract.
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    validate_checks(plan)
    if plan.get('decision') != 'implement':
        raise ValueError('Source study does not authorize an adaptation attempt')
    if plan.get('check_contract_version') == 1 and any(key not in plan for key in ('open_checks', 'blockers', 'scope_notes')):
        raise ValueError('Incomplete check contract')
    checks = plan.get('open_checks', [])
    if not checks and not path.exists():
        return
    if not path.exists():
        raise ValueError('Required check ledger is missing')
    ledger = json.loads(path.read_text(encoding='utf-8'))
    if ledger.get('source_study_sha256') != digest(plan_path) or set(ledger.get('checks', {})) != {c['id'] for c in checks}:
        raise ValueError('Check ledger does not match source-study declaration')
    for check in checks:
        state = ledger['checks'][check['id']]
        if not isinstance(state, dict) or state.get('status') not in {'open', 'closed'}:
            raise ValueError('Invalid check state')
        if state['status'] != 'closed':
            if check['required']:
                raise ValueError('Required check remains open: ' + check['id'])
            continue
        if not isinstance(state.get('evidence'), list) or not state['evidence']:
            raise ValueError('Closed check has no evidence: ' + check['id'])
        for reference in state['evidence']:
            _receipt(attempt, reference, check['id'], ledger['source_study_sha256'], hashes)


def resolve_alignment_checks(attempt: Path, report: dict) -> None:
    """Close only dataset_alignment from actual full-pool execution artifacts."""
    plan_path = attempt / 'source-study.json'
    if not plan_path.is_file() or not report.get('alignment_reports'):
        return
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    checks = [c for c in plan.get('open_checks', []) if c['type'] == 'dataset_alignment']
    if not checks:
        return
    from .paper_experiment import LEVIR_SPLITS
    if report.get('engineering_validation') != 'passed' or report.get('training_pool') != LEVIR_SPLITS['train']:
        raise ValueError('Alignment closure requires a passed complete-pool execution')
    references = []
    for filename in report['alignment_reports']:
        path = Path(filename).resolve(strict=True)
        if not path.is_relative_to(attempt.resolve()):
            raise ValueError('Alignment evidence outside attempt')
        data = json.loads(path.read_text(encoding='utf-8'))
        author, target, mapping = data['author_ids'], data['target_ids'], data['mapping']
        count = LEVIR_SPLITS['train']
        if (len(author) != count or len(target) != count or len(mapping) != count
            or len(set(author)) != count or set(author) != set(target)
            or any(type(index) is not int or not 0 <= index < count for index in mapping)
            or [target[index] for index in mapping] != author):
            raise ValueError('Full-pool alignment evidence is not a bijection')
        references.append({'path': path.relative_to(attempt.resolve()).as_posix(), 'sha256': digest(path)})
    for check in checks:
        # The receipt also binds the raw reports so subsequent changes cannot pass the gate.
        receipt = attempt / ('alignment-check-' + digest(plan_path)[:16] + '-' + str(plan['open_checks'].index(check)) + '.json')
        write_json(receipt, {'check_id': check['id'], 'passed': True, 'source_study_sha256': digest(plan_path),
                            'source_hashes': report['source_hashes'], 'artifacts': references})
        close_check(attempt, check['id'], receipt, report['source_hashes'])


def _bind_artifacts(attempt: Path, paths: list[Path]) -> list[dict]:
    references = []
    for raw in paths:
        path = raw.resolve(strict=True)
        if not path.is_relative_to(attempt.resolve()):
            raise ValueError('Check evidence outside attempt')
        references.append({'path': path.relative_to(attempt.resolve()).as_posix(), 'sha256': digest(path)})
    return references


def _verified_report_path(attempt: Path, report: dict, parity: dict, path_key: str, sha_key: str) -> Path | None:
    raw = parity.get(path_key) or report.get(path_key)
    if not raw or not isinstance(raw, str):
        return None
    path = Path(raw).resolve(strict=True)
    if not path.is_relative_to(attempt.resolve()):
        raise ValueError(f'{path_key} outside attempt')
    expected_sha = parity.get(sha_key) or report.get(sha_key)
    if expected_sha is not None and digest(path) != expected_sha:
        raise ValueError(f'{path_key} sha256 mismatch')
    return path


def _valid_matched_control(report: dict) -> bool:
    if report.get('engineering_validation') != 'passed':
        return False
    outcomes = report.get('outcomes')
    if not isinstance(outcomes, dict):
        return False
    cand, ctrl = outcomes.get('candidate'), outcomes.get('control')
    if not isinstance(cand, dict) or not isinstance(ctrl, dict):
        return False
    cand_updates, ctrl_updates = cand.get('updates'), ctrl.get('updates')
    if (type(cand_updates) is not int or type(ctrl_updates) is not int
            or cand_updates <= 0 or cand_updates != ctrl_updates):
        return False
    cand_counts, ctrl_counts = cand.get('counts'), ctrl.get('counts')
    if (not isinstance(cand_counts, dict) or not cand_counts or cand_counts != ctrl_counts
            or any(type(v) is not int or v <= 0 for v in cand_counts.values())):
        return False
    return (isinstance(cand.get('metrics'), dict) and bool(cand['metrics'])
            and isinstance(ctrl.get('metrics'), dict) and bool(ctrl['metrics']))


def resolve_delivery_checks(attempt: Path, run: Path, report: dict, parity: dict) -> None:
    """Close runtime checks only from real, hash-bound downstream verification artifacts."""
    resolve_alignment_checks(attempt, report)
    plan_path = attempt / 'source-study.json'
    if not plan_path.is_file():
        return
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    checks = plan.get('open_checks', [])
    if not checks:
        return
    plan_hash = digest(plan_path)
    hashes = report['source_hashes']
    exp_report = run / 'experiment-report.json'
    for idx, check in enumerate(checks):
        ctype = check['type']
        artifacts: list[Path] | None = None
        if ctype in {'asset_compatibility', 'checkpoint_compatibility'}:
            if report.get('method_type') == 'training_data_selection':
                check_log = run / 'candidate' / 'check.log'
                if _valid_matched_control(report) and exp_report.is_file() and check_log.is_file():
                    artifacts = [exp_report, check_log]
            elif (parity.get('author_checkpoint_equivalence') == 'passed'
                    or report.get('author_checkpoint_equivalence') == 'passed'):
                raw_path = _verified_report_path(
                    attempt, report, parity, 'author_checkpoint_report', 'author_checkpoint_report_sha256')
                if raw_path is not None:
                    artifacts = [raw_path] + ([exp_report] if exp_report.is_file() else [])
        elif ctype == 'training_validation':
            if report.get('method_type') == 'training_data_selection':
                cand_train = run / 'candidate' / 'train.log'
                ctrl_train = run / 'control' / 'train.log'
                if _valid_matched_control(report) and exp_report.is_file() and cand_train.is_file() and ctrl_train.is_file():
                    artifacts = [exp_report, cand_train, ctrl_train]
            elif (parity.get('training_function_validation') == 'passed'
                    or report.get('training_function_validation') == 'passed'):
                raw_path = _verified_report_path(
                    attempt, report, parity, 'training_function_report', 'training_function_report_sha256')
                if raw_path is not None:
                    artifacts = [raw_path] + ([exp_report] if exp_report.is_file() else [])
        elif ctype == 'matched_control':
            if _valid_matched_control(report) and exp_report.is_file():
                artifacts = [exp_report]
        if artifacts:
            receipt = attempt / f'delivery-check-{plan_hash[:16]}-{idx}.json'
            write_json(receipt, {'check_id': check['id'], 'passed': True, 'source_study_sha256': plan_hash,
                                 'source_hashes': hashes, 'artifacts': _bind_artifacts(attempt, artifacts)})
            close_check(attempt, check['id'], receipt, hashes)
