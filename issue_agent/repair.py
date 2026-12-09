"""在独立 Git 副本中复现、修复并验证缺陷，保存补丁和各阶段结果。"""

import hashlib
import json
import re
import subprocess
import time
from uuid import uuid4
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from prompt_loader import load_prompt
from project_settings import ProjectConfig, load_project_config

from terminal_ui import event
from validation import check, repair_outcome, classify_check

from mini_runner import StageResult, verification_env, verification_python
from dataclasses import asdict, replace
from contracts import ExecutionRequest, ExecutionResult, RepairOutcome, RepairRequest, read_report, write_report

RECORDS = Path(__file__).resolve().parent / "records"


@dataclass
class RepairResult:
    status: str
    report_path: Path
    patch: Path | None = None


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "--no-pager", "-C", str(repo), *args], text=True, encoding="utf-8"
    ).strip()


def submitted_script(content: str) -> str:
    scripts = re.findall(r"(?ms)^```python[ \t]*\n(.*?)^```[ \t]*$", content)
    if scripts and scripts[-1].strip():
        return scripts[-1]
    return ""


def stage(repo: Path, output: Path, task: dict, instructions: str, *, deliver_check: bool = False, project: ProjectConfig | None = None) -> str:
    template = load_prompt("repair-stage", instructions=instructions, deliver_check=deliver_check)
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models import get_model

    class CheckAuthorEnvironment(LocalEnvironment):
        def execute(self, action: dict) -> dict:
            command = action.get("command", "").strip()
            if command in {"git ls-files", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}:
                return super().execute(action)
            if re.fullmatch(r'git show HEAD:[a-zA-Z0-9_./-]+(?: [|] findstr /[Nn] "[a-zA-Z0-9_ .-]+")?', command):
                return super().execute(action)
            return {"returncode": 1, "output": "", "exception_info": "Use git show HEAD:<path> or git ls-files. Deliver the full Python block and submit."}

    class CheckAuthorAgent(DefaultAgent):
        def execute_actions(self, message: dict) -> list[dict]:
            actions = message.get("extra", {}).get("actions", [])
            if any(a.get("command", "").strip() == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" for a in actions):
                code = submitted_script(message.get("content") or "")
                if not code:
                    outputs = [{"returncode": 1, "output": "", "exception_info":
                                "Submission rejected: include the entire script in a fenced python block in the same message as the completion call."}
                               for _ in actions]
                    return self.add_messages(*self.model.format_observation_messages(
                        message, outputs, self.get_template_vars()
                    ))
            return super().execute_actions(message)

    config = get_config_from_spec("mini.yaml")
    agent_type = CheckAuthorAgent if deliver_check else DefaultAgent
    agent = agent_type(
        get_model(config=config.get("model", {})),
        (CheckAuthorEnvironment if deliver_check else LocalEnvironment)(cwd=str(repo), env=verification_env(project) | {"GIT_PAGER": "cat"}),
        **(config.get("agent", {}) | {
            "instance_template": template,
            "step_limit": 90 if deliver_check else 60, "cost_limit": 2,
            "wall_time_limit_seconds": 480, "output_path": output,
        }),
    )
    phase = {"reproduce": "复现", "reproduce-retry": "重试复现"}.get(output.name.split(".")[0], "修复")
    event(phase, "正在准备检查脚本" if deliver_check else "正在克隆副本中修改代码")
    agent.run(json.dumps(task, ensure_ascii=False, default=str))
    result = StageResult.from_trace(output, agent.serialize())
    status = result.exit_status
    write_report(output.with_suffix(".execution.json"), {"schema_version": "1.0",
                 "request": asdict(ExecutionRequest(task.get("task_id", "legacy"), output.stem,
                    "author_check" if deliver_check else "repair", repo, task.get("base_commit"),
                    "git_readonly" if deliver_check else "legacy_local_environment", 480)),
                 "result": asdict(ExecutionResult(output.stem, status, log_path=str(output)))})
    if not deliver_check and status in {"LimitsExceeded", "TimeExceeded"}:
        print(f"Mini {output.stem}: {status}; running outer verification.", flush=True)
        return ""
    if status != "Submitted":
        raise ValueError(f"Mini 阶段 {output.stem} 未完成（{status}），查看 {output}")
    if deliver_check:
        code = submitted_script(result.final_text or "")
        if not code:
            raise ValueError(f"Mini 阶段 {output.stem} 未提交检查脚本，查看 {output}")
        compile(code, str(task["check_script"]), "exec")
        return code
    return ""


@dataclass
class RepairPolicy:
    budget_seconds: int = 1800
    no_progress_limit: int = 3

    def __post_init__(self):
        if self.budget_seconds <= 0 or self.no_progress_limit <= 0:
            raise ValueError("Repair policy limits must be positive")


def candidate_patch(repo: Path, run: Path) -> tuple[Path | None, str]:
    patch = subprocess.check_output(["git", "-C", str(repo), "diff", "--binary", "HEAD"])
    names = subprocess.check_output(["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard", "-z"]).decode("utf8").split("\0")
    for name in filter(None, names):
        diff = subprocess.run(["git", "diff", "--no-index", "--binary", "--", "/dev/null", name],
                              cwd=repo, capture_output=True)
        if diff.returncode not in (0, 1):
            raise RuntimeError(diff.stderr.decode("utf8", errors="replace"))
        patch += diff.stdout
    path = run / "candidate.patch"
    path.write_bytes(patch)
    return (path if patch else None), hashlib.sha256(patch).hexdigest()


def repair_issue(issue: dict, number: int, evidence: str, source: Path | None = None, *, project: ProjectConfig | None = None,
                 request: RepairRequest | None = None, policy: RepairPolicy | None = None) -> RepairResult:
    project = project or load_project_config()
    policy = policy or RepairPolicy()
    python = verification_python(project)
    source = (source or project.source_root).resolve()
    if git(source, "status", "--porcelain"):
        raise ValueError("目标仓库存在未提交修改，请先处理后再修复。")
    base = git(source, "rev-parse", "HEAD")
    if request and request.context.base_commit and request.context.base_commit != base:
        raise ValueError("Source commit changed since diagnosis")
    run = request.context.artifact_root / "repair" if request else RECORDS / f"repair-{number}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    run.mkdir(parents=True, exist_ok=True)
    repo, script, baseline = run / "repo", run / "check.py", run / "baseline"
    report_path = run / "result.json"
    report = read_report(report_path) if report_path.exists() else {
        "issue": issue, "source": str(source), "base": base, "verification_python": str(python),
        "status": "preparing", "history": [], "attempts": 0, "script_version": 0}
    if report["base"] != base or report["issue"] != issue:
        raise ValueError("Saved repair inputs differ from current task")
    if request:
        report["schema_version"] = "1.0"
        report["request"] = asdict(replace(request, context=replace(request.context, base_commit=base, workspace=repo)))
    if report.get("candidate_sha256") and repo.exists():
        _, digest = candidate_patch(repo, run)
        if digest != report["candidate_sha256"]:
            raise ValueError("Workspace differs from saved checkpoint")
    started = time.monotonic()
    stagnant = 0
    previous = None

    def save():
        if repo.exists():
            path, digest = candidate_patch(repo, run)
            if path:
                (run / f"candidate-{digest[:16]}.patch").write_bytes(path.read_bytes())
            report.update(candidate_patch=str(path) if path else None, candidate_sha256=digest,
                          workspace=str(repo), changed_files=git(repo, "diff", "--name-only", "HEAD").splitlines(),
                          untracked_files=git(repo, "ls-files", "--others", "--exclude-standard").splitlines())
        write_report(report_path, report)
        write_report(run / "checkpoint.json", report)

    save()
    try:
        for checkout in (repo, baseline):
            if not checkout.exists():
                subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", "--", str(source), str(checkout)], check=True)
                git(checkout, "remote", "remove", "origin")
            if git(checkout, "rev-parse", "HEAD") != base:
                raise ValueError("Repair baseline changed")
        if git(baseline, "status", "--porcelain"):
            raise ValueError("Validation baseline is not clean")
        task = {"issue": issue, "diagnosis": evidence, "check_script": str(script),
                "source_root": str(repo), "verification_python": str(python), "base_commit": base}
        need_script = not script.exists() or not report.get("before") or classify_check(report["before"]) != "reproduced"
        if script.exists() and report.get("check_sha256") and hashlib.sha256(script.read_bytes()).hexdigest() != report["check_sha256"]:
            raise ValueError("Saved check script changed")
        while time.monotonic() - started < policy.budget_seconds:
            if need_script:
                version = report.get("script_version", 0) + 1
                code = stage(baseline, run / f"check-author-{version}.traj.json",
                             task | {"previous_check": report.get("after") or report.get("before"),
                                     "previous_script": script.read_text(encoding="utf8") if script.exists() else ""},
                             load_prompt("reproduce"), deliver_check=True, project=project)
                if git(baseline, "status", "--porcelain") or git(baseline, "rev-parse", "HEAD") != base:
                    raise ValueError("Check author changed baseline")
                script.write_text(code, encoding="utf8")
                (run / f"check-v{version}.py").write_text(code, encoding="utf8")
                report.update(script_version=version, check_sha256=hashlib.sha256(script.read_bytes()).hexdigest())
            # Always test the same script on the unchanged baseline and the current candidate.
            report["before"] = check(baseline, script, project)
            if git(baseline, "status", "--porcelain") or git(baseline, "rev-parse", "HEAD") != base:
                raise ValueError("Baseline check changed source files")
            if hashlib.sha256(script.read_bytes()).hexdigest() != report["check_sha256"]:
                raise ValueError("Validation script modified itself")
            before_kind = classify_check(report["before"])
            after_kind = None
            if before_kind == "reproduced":
                report["after"] = check(repo, script, project)
                if hashlib.sha256(script.read_bytes()).hexdigest() != report["check_sha256"]:
                    raise ValueError("Candidate check modified validation script")
                after_kind = classify_check(report["after"])
            report.setdefault("history", []).append(dict(script_version=report["script_version"],
                attempt=report["attempts"], before=report["before"], after=report.get("after"),
                before_kind=before_kind, after_kind=after_kind))
            save()
            if after_kind == "passed":
                subprocess.run(["git", "-C", str(repo), "diff", "--check"], check=True)
                path = Path(report["candidate_patch"]) if report.get("candidate_patch") else None
                if path:
                    delivery = run / ("delivery-" + uuid4().hex[:8])
                    subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", str(baseline), str(delivery)], check=True)
                    subprocess.run(["git", "-C", str(delivery), "apply", "--binary", str(path.resolve())], check=True)
                    report["delivery_check"] = check(delivery, script, project)
                    if classify_check(report["delivery_check"]) != "passed":
                        report.update(status="verification_failed", blocker="Exported patch failed clean-clone verification")
                        save()
                        return RepairResult(report["status"], report_path)
                    final = run / "fix.patch"
                    final.write_bytes(path.read_bytes())
                    report.update(status="verified", patch=str(final),
                                  patch_sha256=hashlib.sha256(final.read_bytes()).hexdigest())
                else:
                    report["status"] = "no_patch"
                save()
                return RepairResult(report["status"], report_path, Path(report["patch"]) if report.get("patch") else None)
            if before_kind == "passed":
                report.update(status="unconfirmed", blocker="Original issue was not reproduced on the clean baseline")
                break
            fingerprint = hashlib.sha256(json.dumps(
                [before_kind, after_kind, report["before"].get("output"), (report.get("after") or {}).get("output"),
                 report.get("candidate_sha256")], sort_keys=True).encode()).hexdigest()
            stagnant = stagnant + 1 if fingerprint == previous else 0
            previous = fingerprint
            if stagnant >= policy.no_progress_limit:
                report.update(status="verification_failed", blocker="Repeated evidence without progress; checkpoint retained")
                break
            if before_kind in ("execution_blocked", "environment_blocked") or after_kind in ("execution_blocked", "environment_blocked"):
                report.update(status="verification_failed", blocker="Environment or execution prerequisite blocked; repair environment before resuming")
                break
            need_script = before_kind != "reproduced" or after_kind in ("check_invalid", "unverified")
            if not need_script:
                report["attempts"] += 1
                stage(repo, run / f"fix-{report['attempts']}.traj.json",
                      task | {"previous_check": report["after"], "attempt_history": report["history"],
                              "instruction": "Diagnose the new failure. Replan if prior attempts made no progress. Do not weaken the check."},
                      load_prompt("repair"), project=project)
                if hashlib.sha256(script.read_bytes()).hexdigest() != report["check_sha256"] or git(repo, "rev-parse", "HEAD") != base:
                    raise ValueError("Frozen check or base commit changed")
                save()
        else:
            report.update(status="verification_failed", blocker="Repair time budget exhausted; checkpoint retained")
        save()
        return RepairResult(report["status"], report_path)
    except Exception as error:
        report.update(status="failed", error=str(error))
        save()
        raise


def repair_request(request: RepairRequest, *, project: ProjectConfig | None = None) -> RepairOutcome:
    if request.classification.category != "bug" or request.diagnosis.parse_status != "valid" or request.diagnosis.diagnosis_status not in {
        "confirmed_repo_bug", "reproduction_candidate"
    }:
        raise ValueError("repair requires a valid bug diagnosis or reproduction candidate")
    path = request.context.artifact_root / "repair" / "result.json"
    try:
        repair_issue(request.context.issue, request.context.issue_number, request.diagnosis.evidence,
                     request.context.source_root, project=project, request=request)
    except Exception as error:
        report = read_report(path) if path.is_file() else {}
        write_report(path, report | {"schema_version": "1.0", "request": report.get("request", asdict(request)), "status": "failed",
                                    "error": str(error), "error_type": type(error).__name__})
    outcome = repair_outcome(path)
    write_report(path, read_report(path) | {"outcome": asdict(outcome)})
    return outcome
