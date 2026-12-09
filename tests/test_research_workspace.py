import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent.workspace import WorkspaceConfig, create, git, status, task_identity


def repository(path):
    path.mkdir()
    git(path, "init", "-b", "main")
    git(path, "config", "user.name", "Workspace Test")
    git(path, "config", "user.email", "workspace@example.invalid")
    (path / "model.py").write_text("baseline\n", encoding="utf-8")
    git(path, "add", ".")
    git(path, "commit", "-m", "baseline")
    return path


def settings(root):
    return WorkspaceConfig("test/open-cd", repository(root / "source"), root / "workspaces", root / "artifacts")


def test_real_worktree_isolation_reuse_and_variant(tmp_path):
    config = settings(tmp_path)
    first = create(config, "2401.01234v1", base="main")
    work = Path(first["workspace"])
    (work / "model.py").write_text("candidate\n", encoding="utf-8")
    reused = create(config, "2401.01234v2")
    second = create(config, "2402.12345")
    variant = create(config, "2401.01234", "alternative")
    assert first["task_id"] == reused["task_id"] and reused["dirty"]
    assert (config.source_root / "model.py").read_text() == "baseline\n"
    assert (Path(second["workspace"]) / "model.py").read_text() == "baseline\n"
    assert first["branch"] != variant["branch"]
    with pytest.raises(ValueError, match="clean worktree"):
        status(config, "2401.01234", checkpoint=True)
    assert (work / "model.py").read_text() == "candidate\n"


def test_checkpoint_and_recreate_on_another_clone(tmp_path):
    config = settings(tmp_path)
    report = create(config, "2401.01234")
    work = Path(report["workspace"])
    (work / "model.py").write_text("candidate\n", encoding="utf-8")
    git(work, "add", ".")
    git(work, "commit", "-m", "candidate")
    saved = status(config, "2401.01234", checkpoint=True)
    # Simulate another host with a fresh clone and copied task metadata.
    clone = tmp_path / "new-source"
    subprocess.run(["git", "clone", "--no-hardlinks", str(config.source_root), str(clone)], check=True, capture_output=True)
    moved = WorkspaceConfig(config.repository, clone, tmp_path / "new-workspaces", tmp_path / "new-artifacts")
    shutil.copytree(config.artifact_root, moved.artifact_root)
    restored = create(moved, "2401.01234")
    assert restored["head_commit"] == saved["saved_commit"] != restored["base_commit"]
    assert (Path(restored["workspace"]) / "model.py").read_text() == "candidate\n"
    record = json.loads(next(moved.artifact_root.glob("*/workspace.json")).read_text())
    assert all(str(tmp_path) not in str(value) for value in record.values())
    assert git(config.source_root, "rev-parse", "HEAD") == restored["base_commit"]


def test_refuse_foreign_paths_branches_and_changed_baseline(tmp_path):
    config = settings(tmp_path)
    report = create(config, "2401.01234")
    work = Path(report["workspace"])
    (config.source_root / "model.py").write_text("new baseline\n", encoding="utf-8")
    git(config.source_root, "add", ".")
    git(config.source_root, "commit", "-m", "advance main")
    with pytest.raises(ValueError, match="different baseline"):
        create(config, "2401.01234", base="main")
    git(work, "switch", "-c", "other")
    with pytest.raises(ValueError, match="branch changed"):
        create(config, "2401.01234")
    _, slug, _ = task_identity("2402.12345", "default")
    target = config.workspace_root / slug
    target.mkdir()
    (target / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="Unowned workspace"):
        create(config, "2402.12345")
    assert (target / "keep.txt").read_text() == "keep"


def test_config_relative_paths_environment_and_root_guards(tmp_path):
    config = settings(tmp_path)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"repository": config.repository, "source_root": "source",
                               "workspace_root": "workspaces", "artifact_root": "artifacts"}), encoding="utf-8")
    loaded = WorkspaceConfig.load(path, env={"OPENCD_WORKSPACE_ROOT": "override"})
    assert loaded.source_root == config.source_root and loaded.workspace_root == tmp_path / "override"
    loaded.validate()
    with pytest.raises(ValueError, match="non-nested"):
        WorkspaceConfig(config.repository, config.source_root, config.source_root / "nested", config.artifact_root).validate()
    with pytest.raises(ValueError):
        task_identity("2401.01234", "../../escape")
    with pytest.raises(ValueError):
        WorkspaceConfig.load(path, env={"OPENCD_REPOSITORY": "../.."}).validate()


def test_lock_and_branch_collision_do_not_overwrite(tmp_path):
    config = settings(tmp_path)
    _, slug, branch = task_identity("2401.01234", "default")
    config.artifact_root.mkdir()
    lock = config.artifact_root / ("." + slug + ".lock")
    lock.write_text("another operation", encoding="utf-8")
    with pytest.raises(FileExistsError):
        create(config, "2401.01234")
    assert lock.read_text() == "another operation"
    lock.unlink()
    git(config.source_root, "branch", branch)
    with pytest.raises(ValueError, match="Unowned branch"):
        create(config, "2401.01234")
    assert not (config.workspace_root / slug).exists()
    assert not lock.exists()


def test_interrupted_record_recovery_and_cli_status(tmp_path):
    import os

    config = settings(tmp_path)
    report = create(config, "2401.01234")
    path = Path(report["artifact_directory"]) / "workspace.json"
    record = json.loads(path.read_text())
    record["status"] = "preparing"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert create(config, "2401.01234")["status"] == "ready"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"repository": config.repository, "source_root": str(config.source_root),
        "workspace_root": str(config.workspace_root), "artifact_root": str(config.artifact_root)}), encoding="utf-8")
    process = subprocess.run([sys.executable, "-B", "-m", "research_agent", "workspace", "status",
        "--paper-id", "2401.01234", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1], env=os.environ | {"PYTHONIOENCODING": "utf-8"},
        capture_output=True, text=True, encoding="utf-8")
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)["base_commit"] == report["base_commit"]
    record = json.loads(path.read_text())
    record["workspace_relative"] = "../../escape"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        status(config, "2401.01234")
