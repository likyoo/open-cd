"""Execute frozen regression checks and assess candidate delivery evidence."""

import hashlib
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from contracts import ExecutionResult, RepairOutcome, ValidationResult, read_report
from mini_runner import verification_env, verification_python
from project_settings import ProjectConfig


def check(repo: Path, script: Path, project: ProjectConfig | None = None, *, timeout: float = 120) -> dict:
    started = time.monotonic()
    try:
        result = subprocess.run(
            [str(verification_python(project)), "-B", str(script)], cwd=repo,
            env=os.environ | verification_env(project) | {"PYTHONPATH": str(repo), "PYTHONIOENCODING": "utf-8"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        return asdict(ExecutionResult(script.stem, "finished", result.returncode, result.stdout,
                                     duration_seconds=time.monotonic() - started))
    except (subprocess.TimeoutExpired, OSError, ValueError) as error:
        output = getattr(error, "output", "") or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return asdict(ExecutionResult(script.stem, "timeout" if isinstance(error, subprocess.TimeoutExpired) else "failed",
                                     output=output + "\n" + str(error), error_type=type(error).__name__,
                                     duration_seconds=time.monotonic() - started))



def classify_check(result: dict) -> str:
    """Classify observable execution failures before trusting a script's marker."""
    text = result.get("output", "")
    if result.get("error_type"):
        return "execution_blocked"
    if any(token in text for token in ("ModuleNotFoundError:", "ImportError:",
                                       "Module onnx is not installed", "MISSING_DEPENDENCY:", "onnx: None")):
        return "environment_blocked"
    if any(token in text for token in ("NameError:", "SyntaxError:", "IndentationError:",
                                       "unexpected keyword argument", "UnboundLocalError:")):
        return "check_invalid"
    if result.get("returncode") == 0:
        return "passed"
    if result.get("returncode") == 1 and "REPRODUCED_REPO_BUG" in text:
        return "reproduced"
    return "unverified"



def repair_outcome(path: Path) -> RepairOutcome:
    """Read current or legacy evidence without changing the original artifacts."""
    report = read_report(path)
    before, after = report.get("before"), report.get("after")
    reproduced = bool(before and classify_check(before) == "reproduced")
    passed = bool(reproduced and after and classify_check(after) == "passed")
    patch = report.get("patch")
    script = path.parent / "check.py"
    frozen = bool(script.is_file() and report.get("check_sha256") and
                  hashlib.sha256(script.read_bytes()).hexdigest() == report["check_sha256"])
    patch_exists = bool(patch and Path(patch).is_file() and Path(patch).stat().st_size)
    patch_hash = hashlib.sha256(Path(patch).read_bytes()).hexdigest() if patch_exists else None
    ready = report["status"] == "verified" and passed and frozen and patch_exists
    if report.get("patch_sha256") and patch_hash != report["patch_sha256"]:
        ready = False
    snapshot = report.get("base")
    if patch_hash:
        snapshot = f"{snapshot}+patch:{patch_hash}"
    validation = ValidationResult("candidate_patch", snapshot, before, after, report.get("check_sha256"),
                                  reproduced=reproduced, regression_passed=passed,
                                  failed_checks=tuple(name for name, ok in [("regression", passed), ("frozen_script", frozen),
                                                     ("patch_delivery", ready)] if not ok))
    outcome = RepairOutcome(report["status"], str(path), patch, validation,
                            "ready_for_review" if ready else "not_deliverable",
                            tuple(report.get("changed_files", [])), report.get("error"),
                            "human_review" if ready else "inspect_logs_and_missing_conditions")
    return outcome
