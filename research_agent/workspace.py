"""Portable paper-task worktrees. No integration, training or automatic commits."""

import json
import os
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .arxiv import normalize_id
from .discovery import write_json


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(repo), *args],
                            capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Git command failed")
    return result.stdout.strip()


@dataclass(frozen=True)
class WorkspaceConfig:
    repository: str
    source_root: Path
    workspace_root: Path
    artifact_root: Path
    configuration_path: Path | None = None

    @classmethod
    def load(cls, path: Path | None = None, *, env: dict | None = None) -> "WorkspaceConfig":
        env = os.environ if env is None else env
        data = json.loads(path.read_text(encoding="utf-8")) if path else {}
        if not isinstance(data, dict):
            raise ValueError("workspace config must be an object")
        base = path.resolve().parent if path else Path.cwd()
        values = {}
        for name in ("repository", "source_root", "workspace_root", "artifact_root"):
            value = env.get("OPENCD_" + name.upper(), data.get(name))
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Configure {name} in JSON or OPENCD_{name.upper()}")
            values[name] = value.strip() if name == "repository" else (base / Path(value).expanduser()).resolve()
        return cls(**values, configuration_path=path.resolve() if path else None)

    def validate(self) -> None:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", self.repository) or any(
            part in {".", ".."} for part in self.repository.split("/")
        ):
            raise ValueError("repository must be owner/name")
        source, workspace, artifacts = (p.resolve() for p in (self.source_root, self.workspace_root, self.artifact_root))
        roots = (source, workspace, artifacts)
        if any(a == b or a in b.parents or b in a.parents for i, a in enumerate(roots) for b in roots[i + 1:]):
            raise ValueError("source, workspace and artifact roots must be separate, non-nested directories")
        if Path(git(source, "rev-parse", "--show-toplevel")).resolve() != source:
            raise ValueError("source_root must be the repository root")


def task_identity(paper_id: str, variant: str) -> tuple[str, str, str]:
    paper, _ = normalize_id(paper_id)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", variant) or variant.endswith("-"):
        raise ValueError("variant must be a lowercase slug of 1..40 characters")
    slug = "arxiv-" + paper.replace("/", "-") + "-" + variant
    return paper, slug, "research/" + slug


@contextmanager
def task_lock(config: WorkspaceConfig, slug: str):
    config.artifact_root.mkdir(parents=True, exist_ok=True)
    lock = config.artifact_root / ("." + slug + ".lock")
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()


def record_path(config: WorkspaceConfig, slug: str) -> Path:
    return config.artifact_root / slug / "workspace.json"


def read_record(config: WorkspaceConfig, paper: str, slug: str, branch: str) -> dict:
    data = json.loads(record_path(config, slug).read_text(encoding="utf-8"))
    if (data.get("schema_version") != 1 or data.get("repository") != config.repository or
        data.get("paper_id") != paper or data.get("workspace_relative") != slug or
        data.get("branch") != branch or data.get("task_id") != "arxiv:" + paper + ":" + data.get("variant", "")):
        raise ValueError("Workspace record identity does not match this task/configuration")
    return data


def inspect(config: WorkspaceConfig, record: dict) -> dict:
    workspace = config.workspace_root / record["workspace_relative"]
    if not workspace.is_dir() or Path(git(workspace, "rev-parse", "--show-toplevel")).resolve() != workspace.resolve():
        raise ValueError("Task worktree is missing; use workspace-create to recreate it")
    common = Path(git(workspace, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve()
    if common != Path(git(config.source_root, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve():
        raise ValueError("Worktree belongs to another repository")
    if git(workspace, "symbolic-ref", "--short", "HEAD") != record["branch"]:
        raise ValueError("Worktree branch changed; refusing to reuse it")
    return record | {"workspace": str(workspace), "artifact_directory": str(record_path(config, record["workspace_relative"]).parent),
                     "head_commit": git(workspace, "rev-parse", "HEAD"),
                     "dirty": bool(git(workspace, "status", "--porcelain", "--untracked-files=all"))}


def create(config: WorkspaceConfig, paper_id: str, variant: str = "default", base: str | None = None) -> dict:
    config.validate()
    paper, slug, branch = task_identity(paper_id, variant)
    with task_lock(config, slug):
        path = record_path(config, slug)
        workspace = config.workspace_root / slug
        if path.is_file():
            record = read_record(config, paper, slug, branch)
            if base is not None and git(config.source_root, "rev-parse", "--verify", "--end-of-options", base + "^{commit}") != record["base_commit"]:
                raise ValueError("Existing task has a different baseline; use a new variant")
            if workspace.exists():
                report = inspect(config, record)
                if record["status"] == "preparing":
                    record["status"] = "ready"
                    write_json(path, record)
                    report.update(record)
                return report
        else:
            if workspace.exists():
                raise ValueError("Unowned workspace path already exists")
            if git(config.source_root, "branch", "--list", branch):
                raise ValueError("Unowned branch already exists")
            commit = git(config.source_root, "rev-parse", "--verify", "--end-of-options", (base or "HEAD") + "^{commit}")
            record = {"schema_version": 1, "repository": config.repository, "paper_id": paper, "variant": variant,
                      "task_id": "arxiv:" + paper + ":" + variant, "branch": branch, "base_commit": commit,
                      "saved_commit": commit, "workspace_relative": slug, "status": "preparing",
                      "created_at": datetime.now(timezone.utc).isoformat()}
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, record)
        commit = git(config.source_root, "rev-parse", "--verify", "--end-of-options", record["saved_commit"] + "^{commit}")
        existing = git(config.source_root, "branch", "--list", branch)
        if existing and git(config.source_root, "rev-parse", "refs/heads/" + branch) != commit:
            raise ValueError("Branch has advanced beyond saved record; preserve it and checkpoint the original worktree")
        config.workspace_root.mkdir(parents=True, exist_ok=True)
        if existing:
            git(config.source_root, "worktree", "add", str(workspace), branch)
        else:
            git(config.source_root, "worktree", "add", "-b", branch, str(workspace), commit)
        record["status"] = "ready"
        write_json(path, record)
        return inspect(config, record)


def status(config: WorkspaceConfig, paper_id: str, variant: str = "default", *, checkpoint: bool = False) -> dict:
    config.validate()
    paper, slug, branch = task_identity(paper_id, variant)
    with task_lock(config, slug):
        record = read_record(config, paper, slug, branch)
        report = inspect(config, record)
        if checkpoint:
            if report["dirty"]:
                raise ValueError("Commit or preserve changes first; checkpoint requires a clean worktree")
            record.update(saved_commit=report["head_commit"], status="ready", checkpoint_at=datetime.now(timezone.utc).isoformat())
            write_json(record_path(config, slug), record)
            report.update(record)
        return report
