"""Verify a candidate against its control with the native GPU experiment service."""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from threading import Event, Thread
from pathlib import Path

from .discovery import write_json


ACCEPTANCE_STANDARD = "opencd-engineering-v2"
LEVIR_SPLITS = {"train": 7120, "val": 1024, "test": 2048}


def collection_fields(report: dict) -> dict:
    """Require both model inference preservation and training-function evidence."""
    if report.get('engineering_validation') == 'failed' or report.get('training_function_validation') == 'failed' or report.get('author_checkpoint_equivalence') == 'failed':
        status = 'validation_failed'
    elif report.get('method_type') == 'training_data_selection':
        status = 'awaiting_collection_review' if report.get('engineering_validation') == 'passed' else 'validation_failed'
    elif not (report.get('author_checkpoint_equivalence') == 'passed' and report.get('author_checkpoint_report')):
        status = 'awaiting_author_weight_validation'
    elif not (report.get('training_function_validation') == 'passed' and report.get('training_function_report') and report.get('training_function_report_sha256')):
        status = 'awaiting_training_validation'
    else:
        status = 'awaiting_collection_review'
    return {'status':status,'approval_required':True,'collection_review_ready':status == 'awaiting_collection_review'}


def sample_keys(rows: list, data_root: Path, split: str, layout: dict | None = None) -> set[str]:
    layout=layout or {'before':'A','after':'B','label':'label'}
    selected = set()
    for row in rows:
        before, after = map(Path, row["img_path"])
        label = Path(row["seg_map_path"])
        name = before.resolve().relative_to((data_root/split/layout['before']).resolve()).as_posix()
        expected = [(data_root / split / layout[k] / name).resolve() for k in ('before','after','label')]
        if [p.resolve() for p in (before,after,label)] != expected or name in selected:
            raise ValueError(f"Invalid {split} sample identity: {name}")
        selected.add(name)
    return selected


def no_change_predictions(scores: dict) -> bool:
    """Undefined precision with zero recall and IoU means no predicted positives."""
    try:
        return (math.isnan(float(scores["Precision"])) and float(scores["Recall"]) == 0
                and float(scores["IoU"]) == 0)
    except (KeyError, TypeError, ValueError):
        return False


def changed_scores(path: Path) -> dict:
    if not path.is_file():
        return {}
    header = []
    changed = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("| ").split("|")]
        if cells[0] == "Class":
            header = cells
        elif cells[0] == "changed" and len(header) == len(cells):
            changed = dict(zip(header, cells))
    if no_change_predictions(changed):
        # Ground-truth positives exist, so 2TP / (2TP + FP + FN) equals zero.
        changed["Fscore"] = 0.0
    return changed


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def latest_progress(log: Path) -> str | None:
    try:
        with log.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END) - 8192), os.SEEK_SET)
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        match = re.search(r"(?:Iter|Epoch)\((train|val|test)\)\s*(.*)", line)
        if match:
            phase, stats = match.groups()
            label = {"train":"训练", "val":"验证", "test":"测试"}[phase]
            return f"{label} {stats}"
    return None


def run_with_progress(cmd, env, checkout, log, title, emit):
    finished = Event()

    def watch():
        previous = None
        while not finished.wait(15):
            progress = latest_progress(log)
            if progress and progress != previous:
                emit(title, progress)
                previous = progress

    monitor = Thread(target=watch, daemon=True) if emit else None
    if monitor:
        monitor.start()
    try:
        return subprocess.run(cmd, env=env, cwd=checkout, capture_output=True,
                              encoding="utf-8", errors="replace")
    finally:
        finished.set()
        if monitor:
            monitor.join()


def execute(checkout: Path, directory: Path, candidate: dict, settings: dict, *, emit=None) -> dict:
    entry = Path(settings["entry"]).resolve(strict=True)
    runtime = Path(settings["runtime"]).resolve(strict=True)
    env = os.environ.copy()
    env.update(settings["env"])
    for name in ("OPENCD_DATA_ROOT","OPENCD_FEATURE_WEIGHTS"):
        if name in env:
            env[name] = Path(env[name]).resolve(strict=True).as_posix()
    env["OPENCD_ENGINEERING_INIT"] = "random"
    env["PYTHONUTF8"] = "1"
    env["OPENCD_EXPERIMENT_ENTRY"]=str(Path(settings.get("extension_entry",settings["entry"])).resolve())
    data_root = Path(env["OPENCD_DATA_ROOT"]).resolve(strict=True)
    generated=candidate.get('adapter_strategy')=='generated_selector_v1'
    layout=candidate.get('data_layout',{'before':'A','after':'B','label':'label'}) if generated else {'before':'A','after':'B','label':'label'}
    from .author_dependencies import safe_relative
    if set(layout)!={'before','after','label'} or any(not safe_relative(v) for v in layout.values()):
        raise ValueError('Explicit safe paired data layout required')
    pool = {split:{p.relative_to(data_root/split/layout['before']).as_posix() for p in (data_root/split/layout['before']).rglob('*') if p.is_file()} for split in ('train','val','test')}
    full_counts={split:len(names) for split,names in pool.items()}
    if not generated and full_counts!=LEVIR_SPLITS:
        raise ValueError('Engineering acceptance requires the complete LEVIR-CD 7120/1024/2048 splits')
    if generated and (not all(full_counts.values()) or full_counts['test']!=settings['dataset']['test_pairs']):
        raise ValueError('Configured full new-dataset split counts mismatch')
    selection = bool(candidate.get("author_binding") and candidate.get("verified_author_files"))
    methods = "training_data_selection" if selection else "model_or_module"
    identities = {}
    outcomes = {}
    comparison_signatures=set()
    initial_checkpoints=set()
    project = (checkout / candidate["directory"]).resolve(strict=True)
    if not project.is_relative_to(checkout):
        raise ValueError("Candidate is outside the task checkout")
    fingerprint = {name: digest(project / name) for name in candidate["files"]}
    for role in ("candidate", "control"):
        config = project / (role + ".py")
        work = directory / role
        work.mkdir(exist_ok=False)
        results = {}
        if selection:
            env["OPENCD_ALIGNMENT_REPORT"] = str(work / "sample-alignment.json")
            env['OPENCD_SELECTION_FILE'] = str(work / 'selection.json')
            env['OPENCD_FEATURE_ASSET_REPORT'] = str(work / 'feature-assets.json')
            import hashlib
            env['OPENCD_SELECTION_CONTEXT'] = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        selection_hash = None
        for action in ("check", "train", "test"):
            cmd = [sys.executable, "-B", str(entry), action, "--repo-root", str(checkout),
                   "--runtime", str(runtime), "--config", str(config), "--work-dir", str(work)]
            if generated:
                cmd.extend(['--initial-checkpoint',str(directory/'carrier-init.pth')])
            if action == "test":
                cmd.extend(["--checkpoint", results["train"]["checkpoint"]])
            title = {"check": "GPU 检查", "train": "GPU 训练", "test": "加载检查点测试"}[action]
            group = "候选" if role == "candidate" else "对照"
            if emit:
                from .paper_terminal import format_command
                emit(f"{group} · {title}", f"正在运行。日志：{work / (action + '.log')}")
                emit("运行命令", format_command(cmd), copyable=True)
            completed = run_with_progress(cmd, env, checkout, work / (action + ".log"), f"{group} · 实时进度", emit)
            (work / (action + "-launcher.txt")).write_text(completed.stdout + completed.stderr, encoding="utf-8")
            if completed.returncode:
                raise RuntimeError(f"{role}/{action} failed: inspect {work / (action + '.log')}")
            payload = json.loads(completed.stdout)
            if payload["action"] != action or payload["state"] != "succeeded" or payload["exit_code"] != 0:
                raise RuntimeError(f"{role}/{action} did not complete")
            result = payload["result"]
            module = Path(result["runtime"]["opencd_module"]).resolve()
            if (module != checkout / "opencd/__init__.py" or result["runtime"]["device"] != "cuda:0"
                or Path(payload["config"]).resolve() != config):
                raise RuntimeError("GPU execution provenance mismatch")
            if action == "check":
                counts = result["dataset_counts"]
                expected = dict(full_counts)
                if generated:
                    comparison_signatures.add(result['runtime']['comparison_signature'])
                    initial_checkpoints.add(result['initial_checkpoint_sha256'])
                if selection:
                    expected["train"] = math.ceil(expected["train"] * 0.1)
                if counts != expected:
                    raise ValueError(f"{role} requires dataset sizes {expected}, found {counts}")
                records = json.loads((work / "dataset-samples.json").read_text(encoding="utf-8"))
                identities[role] = {split: sample_keys(records.get(split, []), data_root, split, layout) for split in pool}
                for split,names in identities[role].items():
                    if len(names) != expected[split] or not names <= pool[split]:
                        raise ValueError(f"{role} did not load the expected {split} samples")
                if selection and role == "control" and identities["candidate"]["train"] == identities["control"]["train"]:
                    raise ValueError("Paper and random control selected the same samples; no selection contrast")
            if selection:
                current_selection = digest(work / 'selection.json')
                if selection_hash is not None and current_selection != selection_hash:
                    raise ValueError('Training/test selection differs from checked selection')
                selection_hash = current_selection
            if action == "train":
                count = results["check"]["dataset_counts"]["train"]
                if (result["epoch"] < 1 or result.get("sampler") != "DefaultSampler"
                    or result["iteration"] < max(3, math.ceil(count / result["batch_size"]))):
                    raise ValueError("A complete training pass and more than two updates are required")
            results[action] = result
            if emit:
                detail = result.get("checkpoint") or result.get("dataset_counts") or ""
                emit(f"{group} · {title}完成", f"{result['runtime']['gpu']}\n{detail}", style="green")
        trained = Path(results["train"]["checkpoint"]).resolve(strict=True)
        if (not trained.is_relative_to(work) or Path(results["test"]["checkpoint"]).resolve() != trained
            or results["train"]["iteration"] <= 0 or not results["test"]["metrics"]):
            raise RuntimeError("Missing trained checkpoint or fresh test evidence")
        runtime_facts = results["test"]["runtime"]
        model = runtime_facts.get("backbone_type") or runtime_facts.get("model_type")
        label = model
        if selection:
            label = candidate["author_binding"]["key"] if role == "candidate" else "同样本数随机选样"
        elif role == "candidate" and candidate.get("pair_binding"):
            label = candidate["pair_binding"]["key"].split("@")[-1]
        outcomes[role] = {"model": model, "label": label,
                          "changed_metrics": changed_scores(work / "test.log"),
                          "selection_sha256": selection_hash, "counts": results["check"]["dataset_counts"], "updates": results["train"]["iteration"],
                          "checkpoint": str(trained), "sha256": digest(trained), "metrics": results["test"]["metrics"]}
    if (outcomes["candidate"]["updates"] != outcomes["control"]["updates"]
        or outcomes["candidate"]["counts"] != outcomes["control"]["counts"]):
        raise ValueError("Comparison used unequal update budgets or different split sizes")
    if generated and (len(comparison_signatures)!=1 or len(initial_checkpoints)!=1):
        raise ValueError('Selection and random control did not share carrier initialization/configuration')
    if fingerprint != {name: digest(project / name) for name in candidate["files"]}:
        raise ValueError("Candidate source changed during validation")
    report = {"acceptance_standard": ACCEPTANCE_STANDARD, "method_type": methods,
              "training_pool": full_counts["train"],
              "method_evidence": "pinned_author_selector_and_distinct_matched_control" if selection else "reviewed_model_and_native_gpu_execution",
              "author_checkpoint_equivalence": "unverified",
              "outcomes": outcomes, "source_hashes": fingerprint, "runner_sha256": digest(entry),
              "engineering_validation": "passed", "paper_metrics_reproduced": "unverified"}
    if selection:
        report["feature_asset_requirements"] = candidate.get("feature_asset_requirements", [])
        report["feature_asset_report"] = str(directory / "candidate" / "feature-assets.json") if candidate.get("feature_asset_requirements") else None
        report["alignment_reports"] = [str(directory / role / "sample-alignment.json") for role in ("candidate", "control")]
    write_json(directory / "experiment-report.json", report)
    return report
