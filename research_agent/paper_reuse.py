from .candidate_tree import candidate_paths
"""Revalidate a completed integration before reusing it offline."""

import re
from pathlib import Path

from .arxiv import normalize_id
from .paper_experiment import ACCEPTANCE_STANDARD, collection_fields, digest
from .selected_paper import load
from .workspace import git, status
from .open_checks import require_closed_checks
from .task_contract import require_same_inputs



def validate_delivery(origin, result, candidate, checkout, settings):
    """Check historical evidence identically at both workflow reuse points."""
    from tempfile import TemporaryDirectory
    from . import pair_adapter
    from .paper_review import review
    from .paper_training import check_training_receipt

    if candidate.get('adapter_strategy')=='generated_selector_v1':
        settings=settings|{'entry':str(Path(__file__).with_name('native_experiment.py'))}
    origin = origin.resolve()
    from .environment_preparation import effective_settings
    settings=effective_settings(settings,origin)
    require_same_inputs(origin, settings, result.get('execution_inputs_sha256'))
    require_closed_checks(origin, result["source_hashes"], result.get("source_study_sha256"))
    project = (checkout / candidate['directory']).resolve()
    if not project.is_relative_to(checkout / 'projects'):
        raise ValueError('Candidate is outside projects')
    if result['source_hashes'] != {name: digest(path) for name, path in candidate_paths(project).items()}:
        raise ValueError('Candidate source changed')
    if candidate.get('pair_binding') and candidate.get('adapter_digest') != digest(Path(pair_adapter.__file__)):
        raise ValueError('Model adapter generator changed')
    if candidate.get('author_binding'):
        if not candidate.get('verified_author_files'):
            raise ValueError('Selection evidence lacks pinned author files')
        with TemporaryDirectory() as folder:
            if review(project, candidate, origin, Path(folder))['decision'] != 'validate':
                raise ValueError('Selector contract no longer passes review')
    if candidate.get("execution_adapter_version") == 1:
        from .adaptive_workflow import verify_pinned_candidate
        verify_pinned_candidate(load(origin/"source-study.json"),candidate,load(origin/"source-excerpts.json"),project)
    patch = origin / "candidate.patch"
    report_path = Path(result["experiment_report"]).resolve()
    if (not report_path.is_relative_to(origin.resolve()) or Path(result["patch"]).resolve() != patch.resolve()
        or digest(patch) != result["patch_sha256"]):
        raise ValueError("Historical delivery evidence changed")
    report = load(report_path)
    if (report.get("acceptance_standard") != ACCEPTANCE_STANDARD or report["engineering_validation"] != "passed" or report["source_hashes"] != result["source_hashes"]
        or report["runner_sha256"] != digest(Path(settings["entry"]))):
        raise ValueError("Historical delivery evidence changed")
    if not collection_fields(report)['collection_review_ready']:
        raise ValueError('Historical delivery has incomplete acceptance evidence')
    if report.get('method_type') != 'training_data_selection':
        if candidate.get('execution_adapter_version') == 1:
            from .adaptive_workflow import validate_delivery_evidence
            validate_delivery_evidence(origin,candidate,report,settings)
            return report
        if report.get('evaluation_mode') != 'official_checkpoint_and_training_function':
            raise ValueError('Model requires official and training evidence')
        check_training_receipt(report, origin, report['source_hashes'])
        from .paper_training import verifier_for
        if report['training_verifier_sha256'] != digest(verifier_for(settings, candidate)):
            raise ValueError('Training verifier changed')
        manifest = Path(report['official_manifest']).resolve(strict=True)
        parity = Path(report['author_checkpoint_report']).resolve(strict=True)
        if (not manifest.is_relative_to(origin) or digest(manifest) != report['official_manifest_sha256']
            or report['official_runner_sha256'] != digest(Path(__file__).with_name('official_runner.py'))
            or not parity.is_relative_to(origin) or digest(parity) != report['author_checkpoint_report_sha256']
            or Path(result['author_checkpoint_report']).resolve() != parity):
            raise ValueError('Official evidence or runner changed')
    else:
        if not (candidate.get('author_binding') and candidate.get('verified_author_files')):
            raise ValueError('Selection evidence lacks author binding')
        for role in ('candidate', 'control'):
            outcome = report['outcomes'][role]
            checkpoint = Path(outcome['checkpoint']).resolve(strict=True)
            if not checkpoint.is_relative_to(report_path.parent / role) or digest(checkpoint) != outcome['sha256']:
                raise ValueError('Selection checkpoint changed')
    return report


def reuse(paper, cfg, slug, variant, settings):
    if not re.search(r"v[1-9]\d*(?:\.pdf)?$", paper.strip()):
        return None
    number, version = normalize_id(paper)
    task = cfg.artifact_root / slug
    if not (task / "workspace.json").is_file():
        return None
    for receipt in sorted((task / "attempts").glob("*/delivery.json"), reverse=True):
        origin = receipt.parent
        try:
            result = load(receipt)
            context = load(origin / "workflow.json")
            chosen = load(origin / "selected.json")
            if (context.get("task_id") != f"arxiv:{number}:{variant}"
                or context.get("status") not in {"awaiting_collection_review", "awaiting_author_weight_validation", "awaiting_training_validation"}
                or result.get("status") != context["status"]
                or chosen["paper"]["version"] != version or chosen["paper"]["paper_id"] != number):
                continue
            workspace = status(cfg, number, variant)
            baseline = result["base_commit"]
            if (workspace["base_commit"] != baseline or workspace["head_commit"] != baseline
                or git(cfg.source_root, "rev-parse", "HEAD") != baseline):
                continue
            checkout = Path(workspace["workspace"]).resolve()
            candidate = load(origin / "candidate.json")
            project = (checkout / candidate["directory"]).resolve()
            if not project.is_relative_to(checkout / "projects"):
                continue
            if result['source_hashes'] != {name: digest(path) for name, path in candidate_paths(project).items()}:
                continue
            changes = git(checkout, "status", "--porcelain", "--untracked-files=all").splitlines()
            if any(not row.startswith("?? " + candidate["directory"] + "/") for row in changes):
                continue
            report = validate_delivery(origin, result, candidate, checkout, settings)
            return result | collection_fields(report) | {"reused_from": str(origin), "workspace": str(checkout),
                             "version": version, "reason": "已复用同一论文版本的 GPU 工程验收结果。"}, chosen["paper"]
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            continue
    return None
