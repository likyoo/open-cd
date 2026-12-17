"""Review and apply an accepted candidate to the configured local Open-CD branch."""

import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Optional

import typer

from issue_agent import terminal_ui as ui

from .discovery import write_json
from .open_checks import require_closed_checks
from .task_contract import require_same_inputs
from .paper_experiment import ACCEPTANCE_STANDARD, collection_fields, digest
from .paper_terminal import show_result
from .workspace import git, task_lock
from .workspace_cli import configuration


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(cfg, run: Path) -> tuple:
    run = run.resolve(strict=True)
    if not run.is_relative_to(cfg.artifact_root.resolve()):
        raise ValueError("任务目录必须位于本机配置的实验产物目录中。")
    result = load(run / "workflow.json")
    proof = load(run / "delivery.json")
    if result["status"] != "awaiting_collection_review" or proof["status"] != result["status"]:
        raise ValueError("该任务尚未就绪，或已收录。")
    if proof.get('execution_inputs_sha256'):
        path = run / 'execution-inputs.json'
        if not path.is_file() or digest(path) != proof['execution_inputs_sha256']:
            raise ValueError('Execution input manifest missing or changed')
        if cfg.configuration_path:
            settings=load(cfg.configuration_path).get('experiment',{})
            from .environment_preparation import effective_settings
            require_same_inputs(run,effective_settings(settings,run),proof['execution_inputs_sha256'])
    require_closed_checks(run, proof["source_hashes"], proof.get("source_study_sha256"))
    patch = (run / "candidate.patch").resolve(strict=True)
    report_path = Path(proof["experiment_report"]).resolve(strict=True)
    if (patch.parent != run or not report_path.is_relative_to(run)
        or Path(proof["patch"]).resolve() != patch or digest(patch) != proof["patch_sha256"]):
        raise ValueError("补丁或验收报告与原任务记录不符。")
    report = load(report_path)
    if (report.get("acceptance_standard") != ACCEPTANCE_STANDARD
        or report.get("engineering_validation") != "passed"
        or report.get("source_hashes") != proof["source_hashes"]
        or not collection_fields(report)["collection_review_ready"]):
        raise ValueError("候选尚未通过现行收录标准。")
    if report.get("method_type") != "training_data_selection":
        parity = Path(report["author_checkpoint_report"]).resolve(strict=True)
        if not parity.is_relative_to(run):
            raise ValueError("官方权重报告不属于本次运行。")
        if report.get("author_checkpoint_report_sha256") and digest(parity) != report["author_checkpoint_report_sha256"]:
            raise ValueError("官方权重报告校验失败。")
    if report.get('method_type') != 'training_data_selection':
        from .paper_training import check_training_receipt
        check_training_receipt(report,run,proof['source_hashes'])
    if report.get("official_manifest"):
        manifest = Path(report["official_manifest"]).resolve(strict=True)
        if not manifest.is_relative_to(run) or digest(manifest) != report["official_manifest_sha256"]:
            raise ValueError("官方验收清单与报告不一致。")
    candidate = load(run / "candidate.json")
    if candidate.get("execution_adapter_version") == 1:
        from .adaptive_workflow import verify_pinned_candidate
        plan = load(run/"source-study.json")
        verify_pinned_candidate(plan,candidate,load(run/"source-excerpts.json"),Path(result["workspace"])/candidate["directory"])
        if not cfg.configuration_path:
            raise ValueError('Generated adapter collection requires an explicit runtime configuration')
        from .adaptive_workflow import validate_delivery_evidence
        from .environment_preparation import effective_settings
        validate_delivery_evidence(run,candidate,report,effective_settings(load(cfg.configuration_path).get('experiment',{}),run))
    folder = PurePosixPath(candidate["directory"])
    if len(folder.parts) != 2 or folder.parts[0] != "projects" or folder.name == "..":
        raise ValueError("候选目录必须是 projects 下独立的项目目录。")
    names = set(proof["source_hashes"])
    from .author_dependencies import safe_relative, RESOURCE_SUFFIXES
    if not names or any(not safe_relative(n) or PurePosixPath(n).suffix not in RESOURCE_SUFFIXES | {'.py'} for n in names):
        raise ValueError("候选文件不符合项目范围。")
    files = {str(folder / name) for name in names}
    actual = {line.split("\t",2)[-1] for line in git(cfg.source_root,"apply","--numstat",str(patch)).splitlines()}
    if actual != files:
        raise ValueError("补丁文件清单与验收记录不符。")
    target = cfg.source_root.resolve()
    branch = git(target,"symbolic-ref","--short","HEAD")
    if git(target,"rev-parse","HEAD") != proof["base_commit"]:
        raise ValueError("目标分支版本与验收基线不同，需重新检查补丁。")
    if git(target,"status","--porcelain","--untracked-files=all"):
        raise ValueError("目标工作区有未提交改动，暂缓收录。")
    if any((target / f).exists() for f in files):
        raise ValueError("目标已有同名文件，暂缓收录。")
    git(target,"apply","--check",str(patch))
    return result, proof, patch, target, branch, files


def confirm(cfg, run: Path, *, check: bool = False, display: bool = True) -> None:
    cfg.validate()
    try:
        result, proof, patch, target, branch, files = validate(cfg,run)
        if display:
            show_result(ui,result)
        ui.event("收录目标", f"{target}\n本地分支：{branch}\n补丁将应用到工作区，供检查后提交。")
        if check:
            ui.event("收录预检通过", "补丁可以应用到当前目标分支。", style="green")
            return
        if not typer.confirm("确认将这份候选补丁应用到上述 Open-CD 分支？", default=False):
            ui.event("保留候选", "仍等待收录确认。")
            return
        with task_lock(cfg, "collection-target"):
            result, checked, patch, target, current_branch, files = validate(cfg,run)
            if current_branch != branch or checked["patch_sha256"] != proof["patch_sha256"]:
                raise ValueError("确认期间目标分支或补丁发生变化。")
            git(target,"apply",str(patch))
            folder=PurePosixPath(load(run/'candidate.json')['directory'])
            if any(digest(target / file) != proof["source_hashes"][PurePosixPath(file).relative_to(folder).as_posix()] for file in files):
                raise RuntimeError("应用后文件校验失败，请检查目标工作区。")
            record = {"status":"applied_to_target","target":str(target),"branch":branch,
                      "patch_sha256":proof["patch_sha256"],"applied_at":datetime.now(timezone.utc).isoformat()}
            write_json(run / "collection.json",record)
            write_json(run / "workflow.json", result | record)
        ui.event("候选已收录到本地工作区", f"{target}\n分支：{branch}",style="green")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        ui.event("收录暂停", str(error), style="yellow")
        raise typer.Exit(1) from error


def review_candidate(run: Path = typer.Argument(...),
                     config: Optional[Path] = typer.Option(None),
                     check: bool = typer.Option(False, "--check")) -> None:
    """Open a completed task for release approval without rerunning it."""
    confirm(configuration(config),run,check=check)
