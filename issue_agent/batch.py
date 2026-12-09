"""Serial, resumable execution of a frozen GitHub Issue manifest."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def numbers(manifest: dict) -> list[int]:
    result = [row["number"] for row in manifest["issues"] if "pull_request" not in row]
    if any(type(n) is not int or n < 1 for n in result) or len(set(result)) != len(result):
        raise ValueError("Invalid or duplicate Issue numbers")
    return result


def run(directory: Path, timeout: int = 3600) -> None:
    from github_client import prepare_snapshot
    from project_settings import load_project_config
    from minisweagent.config import get_config_from_spec
    import yaml

    directory = directory.resolve(strict=True)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    project = load_project_config()
    if project.github_repo != manifest["repository"]:
        raise ValueError("Manifest repository differs from configured project")
    selected = numbers(manifest)
    config_dir = directory / "config"
    config_dir.mkdir(exist_ok=True)
    config = get_config_from_spec("mini.yaml")
    config.setdefault("agent", {})["context_manager"] = {"enabled": True, "evidence_root": str(directory / "e")}
    (config_dir / "mini.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    env = os.environ | {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MSWEA_CONFIG_DIR": str(config_dir),
                        "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    state = dict(repository=project.github_repo, total=len(selected), status="running", pid=os.getpid(),
                 context_manager_enabled=True, started_at=datetime.now(timezone.utc).isoformat(), results=[])
    lock = directory / "batch.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    try:
        state["status"] = "collecting"
        write(directory / "summary.json", state)
        snapshot = prepare_snapshot(directory, manifest)
        state["status"] = "running"
        for number in selected:
            target = directory / f"issue-{number}"
            target.mkdir(exist_ok=True)
            result_path = target / "result.json"
            if result_path.exists():
                state["results"].append(json.loads(result_path.read_text(encoding="utf-8")))
                continue
            state.update(current_issue=number, completed=len(state["results"]))
            write(directory / "summary.json", state)
            started = time.monotonic()
            with (target / "worker.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(Path(__file__).with_name("issue_agent.py")),
                                            "--issue", str(number), "--snapshot", str(snapshot)], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           env=env | {"MSWEA_ISSUE_RECORDS_ROOT": str(target)}, cwd=Path(__file__).resolve().parents[1])
                state["worker_pid"] = process.pid
                write(directory / "summary.json", state)
                try:
                    returncode = process.wait(timeout=timeout)
                    status = "finished" if returncode == 0 else "failed"
                except subprocess.TimeoutExpired:
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
                    returncode = process.wait()
                    status = "timeout"
            workflows = sorted(target.glob("workflow-*/workflow.result.json"))
            report = json.loads(workflows[-1].read_text(encoding="utf-8")) if workflows else {}
            result = dict(issue=number, status=status, returncode=returncode,
                          outcome=report.get("outcome"), error=report.get("error"), elapsed_seconds=round(time.monotonic()-started, 2),
                          workflow=str(workflows[-1]) if workflows else None, log=str(target / "worker.log"))
            write(result_path, result)
            state["results"].append(result)
            state.update(completed=len(state["results"]), worker_pid=None)
            write(directory / "summary.json", state)
        state.update(status="completed", current_issue=None, completed=len(state["results"]),
                     finished_at=datetime.now(timezone.utc).isoformat())
        write(directory / "summary.json", state)
    except BaseException as error:
        state.update(status="collection_blocked" if state["status"] == "collecting" else "interrupted", error_type=type(error).__name__)
        write(directory / "summary.json", state)
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("timeout must be positive")
    run(args.directory, args.timeout)
