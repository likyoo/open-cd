from .experience import record_event, advice
"""Bounded candidate correction, comparison and reviewable patch delivery."""

import json
import os
import re
import subprocess
from pathlib import Path

from .discovery import write_json
from .paper_candidate import generate
from .paper_experiment import ACCEPTANCE_STANDARD, collection_fields, digest, execute
from .paper_review import review
from .paper_official import official
from .paper_training import training
from .validation_failure import classify_failure
from .native_toolchain import NativeToolchainError
from .workspace import git
from .paper_harness import checkpoint, fingerprint, repair, source_hashes
from .open_checks import require_closed_checks, resolve_delivery_checks
from .task_contract import preparation, input_fingerprint, require_same_inputs


def _collect_verified_repairs(attempt: Path) -> tuple[list[dict], list[Path]]:
    history: list[dict] = []
    evidence: list[Path] = []
    runs = sorted(
        (p for p in attempt.glob("validation-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
    )
    for prior_run in runs:
        receipt_path = prior_run / "repair-receipt.json"
        if not receipt_path.is_file():
            continue
        item = {"validation": prior_run.name, "receipt": json.loads(receipt_path.read_text(encoding="utf-8"))}
        evidence.append(receipt_path)
        for key, filename in (
            ("problem", "repair-request.json"),
            ("failure", "execution-failure.json"),
            ("proposal", "repair-proposal.json"),
        ):
            file_path = prior_run / filename
            if file_path.is_file():
                item[key] = json.loads(file_path.read_text(encoding="utf-8"))
                evidence.append(file_path)
        history.append(item)
    return history, evidence


def _integration_summary(run: Path, candidate: dict, report: dict, result: dict) -> tuple[dict, list[Path]]:
    summary = {
        "method_type": report.get("method_type"),
        "changed_paths": result.get("changed_paths", []),
        "author_checkpoint_equivalence": result.get("author_checkpoint_equivalence"),
        "training_function_validation": result.get("training_function_validation"),
        "pair_binding": {
            k: candidate["pair_binding"].get(k)
            for k in ("input_mode", "spatial_protocol")
            if candidate.get("pair_binding") and candidate["pair_binding"].get(k) is not None
        },
    }
    evidence: list[Path] = []
    manifest_path = run / "official-manifest.json"
    if manifest_path.is_file():
        evidence.append(manifest_path)
        protocol = json.loads(manifest_path.read_text(encoding="utf-8")).get("protocol", {})
        summary["protocol"] = {
            k: protocol.get(k)
            for k in ("input_mode", "channels", "output_kind", "output_index", "strip_prefix", "state_dict_key", "spatial_protocol", "training_loss")
            if protocol.get(k) is not None
        }
    return summary, evidence


def delivery(plan: dict, checkout: Path, attempt: Path, slug: str, candidate: dict, settings: dict, *, emit=None) -> dict:
    if candidate.get('adapter_strategy')=='generated_selector_v1':
        settings=settings|{'entry':str(Path(__file__).with_name('native_experiment.py')),'extension_entry':settings['entry']}
    if settings.get('validation_mode','engineering') not in {'interface','inference','engineering'}:
        raise ValueError('Invalid validation_mode')
    if candidate.get('execution_adapter_version') == 1:
        from .adaptive_workflow import deliver
        return deliver(plan, checkout, attempt, slug, candidate, settings, emit=emit)
    if plan.get('open_checks') or plan.get('check_contract_version') == 1:
        saved = json.loads((attempt / 'source-study.json').read_text(encoding='utf-8'))
        if any(saved.get(key) != plan.get(key) for key in ('decision', 'open_checks', 'blockers', 'scope_notes')):
            raise ValueError('Delivery checks differ from the persisted source study')
    plan_hash = digest(attempt / 'source-study.json') if (attempt / 'source-study.json').is_file() else None
    gaps = preparation(plan, settings, attempt)
    if candidate.get('adapter_strategy')=='generated_selector_v1':
        from .adaptive_workflow import resource_gaps
        gaps=resource_gaps(plan,settings)
    if candidate.get('feature_asset_requirements'):
        raw = settings.get('env', {}).get('OPENCD_FEATURE_WEIGHTS') or os.environ.get('OPENCD_FEATURE_WEIGHTS')
        if not raw or not Path(raw).is_file():
            gaps.append({'type': 'local_feature_weights_required', 'required': candidate['feature_asset_requirements']})
            write_json(attempt / 'feature-preparation.json', {'gaps': gaps})
    if gaps:
        return {'status': 'needs_evidence', 'failure_category': 'capability_or_resource_gap',
                'reason': 'Execution contract requires preparation; see preparation.json', 'preparation_gaps': gaps}
    inputs_path = attempt / 'execution-inputs.json'
    if not inputs_path.exists():
        write_json(inputs_path, input_fingerprint(settings, plan))
    input_hash = digest(inputs_path)
    require_same_inputs(attempt, settings, input_hash)
    execution_advice=advice('validation',attempt)
    write_json(attempt/'validation-experience-advice.json',{'scope':'advisory_only_not_execution_evidence','guidance':execution_advice})
    if execution_advice and emit: emit('执行前经验提示',execution_advice)
    selection_policy=bool(candidate.get('author_binding') and candidate.get('verified_author_files'))
    write_json(attempt / 'validation-policy.json', {
        'contribution_type': 'training_data_selection' if selection_policy else 'model_or_module',
        'initialization': 'configured_carrier_model_and_source_required_feature_weights' if selection_policy else 'official_checkpoint',
        'evaluation': 'matched_selected_and_equal_size_random_control_full_validation_test' if selection_policy else 'matched_full_test_split',
        'training': 'existing_contribution_specific_selector_gate' if selection_policy else 'loss_gradient_parameter_update_64_to_128',
        'persistence': 'existing_selector_experiment_receipts' if selection_policy else 'save_optimizer_resume_new_process_test',
        'scientific_reproduction': 'unverified', 'collection': 'existing_manual_approval_required',
    })
    project = checkout / candidate["directory"]
    base = git(checkout, "rev-parse", "HEAD")
    recorded_base = json.loads((attempt / "workflow.json").read_text(encoding="utf-8"))["base_commit"]
    if base != recorded_base:
        raise RuntimeError("Candidate checkout differs from the recorded baseline")
    prior = sorted((attempt / 'checkpoints').glob('*.json'))
    seen = {json.loads(p.read_text(encoding='utf-8')).get('failure_fingerprint') for p in prior}
    index = max([int(p.name.split('-')[-1]) for p in attempt.glob('validation-*') if p.is_dir()] or [0])
    max_rounds = int(settings.get('max_validation_rounds', 4))
    rounds_in_call = 0
    while True:
        rounds_in_call += 1
        if rounds_in_call > max_rounds:
            checkpoint(attempt, checkout, candidate, 'max_rounds_exceeded', rounds=max_rounds)
            return {'status': 'validation_failed',
                    'reason': f'已达到最大审核/修正轮数上限（{max_rounds} 轮），已保存检查点并停止，避免无限循环。',
                    'attempt': str(attempt)}
        index += 1
        run = attempt / f"validation-{index}"
        run.mkdir(exist_ok=False)
        checkpoint(attempt, checkout, candidate, 'review_requested', validation=str(run))
        try:
            judgement = review(project, candidate, attempt, run)
        except ValueError as error:
            judgement = {'decision': 'repair', 'findings': [str(error)]}
        checkpoint(attempt, checkout, candidate, 'review_completed', judgement=judgement)
        feedback = judgement["findings"]
        issues = judgement.get('issues', [])
        if judgement['decision'] == 'repair' and issues and all(i.get('category') == 'resource_gap' for i in issues):
            write_json(attempt / 'resource-preparation.json', {'issues': issues, 'validation': str(run)})
            return {'status': 'needs_evidence', 'failure_category': 'resource_gap',
                    'reason': 'Required resources need preparation; candidate regeneration cannot supply them',
                    'attempt': str(attempt), 'validation': str(run)}
        if emit:
            label = "通过，开始 GPU 验证" if judgement["decision"] == "validate" else "需修正"
            emit(f"候选审核 · 第 {index} 次", label + "\n" + "\n".join(feedback))
        if judgement["decision"] == "validate":
            selection = bool(candidate.get("author_binding") and candidate.get("verified_author_files"))
            parity = {}
            try:
                if settings.get('validation_mode') == 'interface':
                    from .interface_probe import probe
                    result=probe(checkout,candidate,settings,run)
                    checkpoint(attempt,checkout,candidate,'interface_completed',evidence=result)
                    return result|{'attempt':str(attempt)}
                if selection:
                    report = execute(checkout, run, candidate, settings, emit=emit)
                    write_json(run / 'selector-validation-scope.json', {
                        'scope': 'selector_engineering_only',
                        'official_model_validation': 'not_applicable',
                        'scientific_reproduction': 'unverified',
                    })
                else:
                    hashes = {name: digest(project / name) for name in candidate["files"]}
                    checkpoint(attempt, checkout, candidate, 'official_requested', validation=str(run))
                    parity = official(plan, checkout, candidate, settings, run, emit)
                    checkpoint(attempt, checkout, candidate, 'official_completed', evidence=parity)
                    checkpoint(attempt, checkout, candidate, 'training_requested', validation=str(run))
                    if settings.get('validation_mode', 'engineering') == 'inference':
                        parity.update(training_function_validation='pending', training_function_reason='Inference-only mode; training not executed')
                    else:
                        parity.update(training(plan,checkout,candidate,settings,run,parity,emit))
                    checkpoint(attempt, checkout, candidate, 'training_completed', evidence=parity)
                    if hashes != {name: digest(project / name) for name in candidate["files"]}:
                        raise ValueError("Candidate changed during official checkpoint testing")
                    outcome = parity.get("author_checkpoint_equivalence", "unverified")
                    report = {
                        "acceptance_standard": ACCEPTANCE_STANDARD,
                        "method_type": "model_or_module",
                        "evaluation_mode": "official_checkpoint_and_training_function",
                        "engineering_validation": "passed" if outcome == "passed" and parity.get("training_function_validation") == "passed" else ("failed" if "failed" in (outcome,parity.get("training_function_validation")) else "pending"),
                        "source_hashes": hashes,
                        "runner_sha256": digest(Path(settings["entry"])),
                        "paper_metrics_reproduced": "unverified",
                        "author_checkpoint_equivalence": outcome,
                    } | parity
                    if parity.get("author_checkpoint_report"):
                        report["author_checkpoint_report_sha256"] = digest(Path(parity["author_checkpoint_report"]))
                    write_json(run / "experiment-report.json", report)
                    if report['engineering_validation'] == 'failed':
                        raise ValueError(report.get('training_function_reason', 'Official or training validation failed'))
            except (RuntimeError, ValueError) as error:
                logs = sorted(run.rglob("*.log"), key=lambda p:p.stat().st_mtime, reverse=True)
                feedback = [str(error)] + [p.read_text(encoding="utf-8",errors="replace")[-5500:] for p in logs[:1]]
                record_event('repair','execution_failure',run,{'feedback':feedback},['execution_failure'])
                failure = classify_failure("\n".join(feedback))
                write_json(run / 'execution-failure.json', {'category': failure, 'evidence': feedback})
                import_failure = any(token in '\n'.join(feedback).lower() for token in ('modulenotfounderror', 'importerror:'))
                if isinstance(error, NativeToolchainError) or (failure != 'model_implementation_error' and not import_failure):
                    checkpoint(attempt, checkout, candidate, 'execution_blocked',
                               failure_category=failure, validation=str(run), findings=feedback)
                    return {'status': 'validation_blocked', 'failure_category': failure,
                            'reason': feedback[0], 'attempt': str(attempt), 'validation': str(run)}

            else:
                try:
                    require_same_inputs(attempt, settings, input_hash)
                    resolve_delivery_checks(attempt, run, report, parity)
                    require_closed_checks(attempt, report['source_hashes'], plan_hash)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    checkpoint(attempt, checkout, candidate, 'open_checks_blocked', findings=[str(error)])
                    return {'status': 'needs_evidence', 'reason': str(error), 'collection_review_ready': False,
                            'attempt': str(attempt), 'validation': str(run),
                            'experiment_report': str(run / 'experiment-report.json')}
                if base != git(checkout, "rev-parse", "HEAD"):
                    raise RuntimeError("Task baseline changed during the experiment")
                patch = bytearray()
                for name in candidate["files"]:
                    relative = (project / name).relative_to(checkout).as_posix()
                    difference = subprocess.run(["git","diff","--no-index","--binary","--","/dev/null",relative],
                                                cwd=checkout,capture_output=True)
                    if difference.returncode != 1:
                        raise RuntimeError("Cannot export candidate file: " + relative)
                    patch.extend(difference.stdout)
                path = attempt / "candidate.patch"
                path.write_bytes(patch)
                subprocess.run(["git","apply","--reverse","--check",str(path)],cwd=checkout,check=True)
                environment = os.environ | {"GIT_INDEX_FILE":str(run / "base.index")}
                subprocess.run(["git","read-tree",base],cwd=checkout,env=environment,check=True)
                subprocess.run(["git","apply","--cached","--check",str(path)],cwd=checkout,env=environment,check=True)
                result = {**collection_fields(report), "base_commit":base, "author_commit":plan["commit"],
                          "changed_paths":[f"{candidate['directory']}/{name}" for name in candidate["files"]],
                          "author_checkpoint_equivalence":report["author_checkpoint_equivalence"],
                          "engineering_validation":report["engineering_validation"],
                          "acceptance_standard":report["acceptance_standard"],"scientific_reproduction":"unverified",
                          "experiment_report":str(run / "experiment-report.json"),"patch":str(path),
                          "patch_sha256":digest(path),"source_hashes":report["source_hashes"]}
                if plan_hash is not None:
                    result['source_study_sha256'] = plan_hash
                result['execution_inputs_sha256'] = input_hash
                result.update(parity)
                if report.get('training_function_validation') in {'pending','failed'} and parity.get('author_checkpoint_equivalence') == 'passed':
                    result['reason'] = report.get('training_function_reason','训练功能证据不足。')
                write_json(attempt / "candidate.json",candidate)
                write_json(attempt / "delivery.json",result)
                repair_history, repair_evidence = _collect_verified_repairs(attempt)
                if repair_history:
                    record_event('repair', 'repair_verified', run,
                                 {'problems_and_solutions': repair_history, 'delivery': result},
                                 ['execution_failure'], extra_evidence=repair_evidence)
                if report.get('engineering_validation') == 'passed':
                    pattern_summary, pattern_evidence = _integration_summary(run, candidate, report, result)
                    record_event('candidate', 'integration_verified', run,
                                 {'integration_pattern': pattern_summary},
                                 ['stage_entry'], extra_evidence=pattern_evidence)
                record_event('review','delivery_completed',run,result,['stage_entry'])
                checkpoint(attempt, checkout, candidate, 'delivered', result=result)
                return result
        write_json(run / "repair-request.json", {"findings":feedback})
        normalized = [re.sub(r'validation-\d+', 'validation-N', item) for item in feedback]
        signature = fingerprint({'source': source_hashes(checkout, candidate), 'findings': normalized})
        if signature in seen:
            checkpoint(attempt, checkout, candidate, 'no_progress', failure_fingerprint=signature, findings=feedback)
            return {'status': 'validation_failed', 'reason': '重复相同候选及失败依据，已保存检查点；停止无进展修复。', 'attempt': str(attempt)}
        seen.add(signature)
        checkpoint(attempt, checkout, candidate, 'repair_requested', failure_fingerprint=signature, findings=feedback)
        if emit:
            emit('修正候选', feedback[0], style='yellow')
        before = source_hashes(checkout, candidate)
        try:
            if candidate.get('verified_author_files') or candidate.get('pair_binding'):
                candidate = repair(plan, checkout, attempt, candidate, feedback, run)
            else:
                candidate = generate(plan, checkout, attempt, slug, previous=candidate, feedback=feedback, output=run, emit=emit)
        except (ValueError, RuntimeError) as error:
            checkpoint(attempt, checkout, candidate, 'repair_unavailable', reason=str(error))
            return {'status': 'validation_failed', 'reason': str(error), 'attempt': str(attempt)}
        write_json(attempt / 'candidate.json', candidate)
        checkpoint(attempt, checkout, candidate, 'repaired', failure_fingerprint=signature)
        if source_hashes(checkout, candidate) == before:
            return {'status': 'validation_failed', 'reason': '修复没有产生候选变化，已保存检查点。', 'attempt': str(attempt)}
