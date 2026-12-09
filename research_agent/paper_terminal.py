"""Display single-paper results with the Issue Agent's terminal components."""

import json
import math
import os
import re
import shlex
from pathlib import Path

from .paper_experiment import changed_scores, no_change_predictions


def format_command(args: list[str]) -> str:
    if os.name == "nt":
        quoted = ["'" + item.replace("'", "''") + "'" for item in args]
        return "& " + " ".join(quoted)
    return shlex.join(args)


def _show_scores(ui, path: Path, manifest: dict | None = None) -> None:
    from rich.table import Table

    report = json.loads(path.read_text(encoding="utf-8"))
    table = Table("实验组", "更新", "训练/验证/测试", "变化 F1", "变化 IoU", "mFscore", "mIoU")

    def number(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def score(value):
        return "—" if value is None else f"{value:.2f}%"

    ui.event("数据选择工程验收 · 候选与 baseline", "以下分数来自候选选择策略与等大小随机对照的实际训练检查点，仅用于该选择方法的工程验收，不代表论文完整训练效果。")
    values = {}
    all_background = []
    for role, label in (("candidate", "候选"), ("control", "对照")):
        item = report["outcomes"][role]
        counts = item["counts"]
        changed = item.get("changed_metrics") or changed_scores(path.parent / role / "test.log")
        metrics = item["metrics"]
        predicts_no_change = no_change_predictions(changed)
        values[role] = [number(value) for value in (0.0 if predicts_no_change else changed.get("Fscore"), changed.get("IoU"),
                                                    metrics.get("mFscore"), metrics.get("mIoU"))]
        model = item.get("label") or item.get("model")
        if role == "candidate" and not model and (manifest or {}).get("pair_binding"):
            model = manifest["pair_binding"]["key"].split("@")[-1]
        if not model:
            config = path.parent / role / "resolved-config.py"
            if config.is_file():
                found = re.search(r"backbone\s*=\s*dict\([^()]*?type=['\"]([^'\"]+)", config.read_text(encoding="utf-8"), re.S)
                if found:
                    model = found.group(1)
        model = {"ELGCNet": "ELGC-Net", "FC_Siam_diff": "FC-Siam-Diff"}.get(model, model)
        row_label = f"{label} · {model}" if model else label
        if predicts_no_change:
            all_background.append(row_label)
        table.add_row(row_label, str(item["updates"]), " / ".join(str(counts[s]) for s in ("train", "val", "test")),
                      *(score(value) for value in values[role]))
    table.add_row("候选−对照", "—", "—", *(f"{a-b:+.2f} pp" if a is not None and b is not None else "—"
                                         for a, b in zip(values["candidate"], values["control"])))
    ui.console.print(table)
    if all_background:
        ui.event("变化类结果", "、".join(all_background) + " 在测试集中没有预测出变化像素，变化类 F1 为 0。"
                 "原始 mFscore 跳过了该类的空值，不能当作两类平均 F1。", style="yellow")
    if report.get("paper_metrics_reproduced") == "unverified":
        scope = "完整训练池选样、等大小对照及完整验证/测试集的工程验收；未执行论文完整训练协议。" if report.get("acceptance_standard") else "历史短程检查。论文效果复现仍待正式训练和完整测试。"
        ui.event("实验范围", scope)


def _show_official_scores(ui, result: dict) -> None:
    reference = result.get("author_checkpoint_report")
    if not reference:
        return
    path = Path(reference)
    if not path.is_file():
        ui.event("官方权重对测", f"无法读取报告：{path}", style="yellow")
        return
    official = json.loads(path.read_text(encoding="utf-8"))
    rows = [
        f"{label}：变化类 F1 {official[role]['changed_f1']:.2%}，IoU {official[role]['changed_iou']:.2%}"
        for label, role in (("作者原版", "author"), ("Open-CD 接入版", "opencd"))
    ]
    passed = result.get("author_checkpoint_equivalence") == "passed"
    outcome = "效果保持通过" if passed else "效果保持待核查"
    ui.event("测试结果",
             "\n".join([outcome, *rows, f"完整测试集：{official['test_pairs']} 对", str(path)]),
             style="green" if passed else "yellow")


def show_result(ui, result: dict) -> None:
    status = result["status"]
    label, color = {
        "awaiting_author_weight_validation": ("已交付工程候选，等待官方权重对测", "yellow"),
        "awaiting_training_validation": ("效果保持通过，等待训练功能验收", "yellow"),
        "awaiting_collection_review": ("工程验证通过，等待正式收录审核", "green"),
        "deferred": ("暂缓集成", "yellow"),
        "needs_evidence": ("需要补充证据", "yellow"),
        "failed": ("执行失败", "red"),
        "validation_failed": ("验证失败", "red"),
        "existing_candidate_needs_review": ("已有候选需要核对", "yellow"),
    }.get(status, (status, "cyan"))
    explanation = result.get("reason", "")
    ui.event("处理结果", f"{label}\n{explanation}\n状态：{status}", style=color)
    ui.event("任务记录", result["directory"])
    if status in {"awaiting_collection_review", "awaiting_author_weight_validation", "awaiting_training_validation", "validation_failed"} and result.get("experiment_report") and result.get("patch"):
        report = Path(result["experiment_report"])
        patch = Path(result["patch"])
        manifest = patch.parent / "candidate.json"
        candidate = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
        _show_official_scores(ui, result)
        evidence = {}
        if report.is_file():
            evidence = json.loads(report.read_text(encoding="utf-8"))
            selection = (evidence.get("method_type") == "training_data_selection"
                         or bool(candidate.get("author_binding") and candidate.get("verified_author_files")))
            if selection and evidence.get("outcomes"):
                _show_scores(ui, report, candidate)
        if status == "awaiting_author_weight_validation":
            ui.event("作者权重一致性", "待对测。补丁供检查，尚未进入收录确认。", style="yellow")
        if evidence.get('training_function_validation'):
            ui.event('训练功能', '状态：'+evidence['training_function_validation']+'\n'+str(evidence.get('training_function_report') or evidence.get('training_function_reason','')))
        ui.event("GPU 实验报告", report)
        if status == "awaiting_collection_review":
            ui.event("已生成候选补丁 · 等待你确认", f"{patch}\n候选代码位于独立工作区。确认后才可收录到目标分支。")
        else:
            ui.event("已生成候选补丁 · 待验收证据", patch)
        if candidate:
            paths = result.get("changed_paths") or [candidate["directory"] + "/" + p for p in candidate["files"]]
            ui.event("补丁改动范围", "\n".join(paths))
