"""
Issue Agent 入口：获取 Issue，自动分类，再进入问答、只读诊断或待处理提示。

"""

import argparse
import json
import os
from datetime import datetime
from dataclasses import replace
from pathlib import Path

from project_settings import load_project_config

from terminal_ui import event, header, show_workflow

from classifier import classify_issue
from github_client import fetch_issue, read_snapshot
from discussion import review_discussion
from contracts import TaskContext, WorkflowResult, read_report, write_report
from repair import git
from workflow import handle_issue as run_workflow


ROUTES = {
    "question": "仓库问答：只读查代码，生成回复草稿",
    "bug": "故障诊断：只读排查，生成诊断与回复草稿",
    "feature_request": "功能请求：输出待评估说明",
    "needs_info": "信息不足：输出补充信息提示",
}


def handle_issue(issue: dict, number: int, classification: dict, classify_only: bool = False, **options) -> WorkflowResult:
    project = options.get("project") or load_project_config()
    context = options.pop("context", None) or TaskContext.create(
        issue, number, project.github_repo, project.source_root, Path(__file__).resolve().parent / "records")
    result = run_workflow(context, classification, classify_only=classify_only, **options)
    if result.classification:
        event("分类", result.classification.category)
        if classify_only or options.get("verbose"):
            event("依据", result.classification.reason)
    show_workflow(result)
    event("汇总记录", context.artifact_root / "workflow.result.json")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue", type=int, required=True, help="要处理的 Issue 编号")
    parser.add_argument("--classify-only", action="store_true", help="只检查分类和处理去向，不启动 Mini")
    parser.add_argument("--interactive", action="store_true", help="诊断和问答时逐条确认 Mini 命令")
    parser.add_argument("--verbose", action="store_true", help="展开 Issue 正文和自动诊断的工具输出")
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args(argv)
    if args.issue < 1:
        parser.error("Issue 编号必须大于 0")

    workflow_result = None
    try:
        project = load_project_config()
        records = Path(os.environ.get("MSWEA_ISSUE_RECORDS_ROOT", str(Path(__file__).resolve().parent / "records")))
        context = TaskContext.create({}, args.issue, project.github_repo, project.source_root,
                                     records)
        workflow_result = WorkflowResult(context)
        workflow_result.save()
        issue = (read_snapshot(args.snapshot, project.github_repo, args.issue) if args.snapshot
                 else fetch_issue(project.github_repo, args.issue))
        context = replace(context, issue=issue, base_commit=git(project.source_root, "rev-parse", "HEAD"))
        workflow_result.context = context
        workflow_result.save()
        header(args.issue, issue["title"], issue["url"])
        if args.verbose:
            print("正文：\n", issue["body"])
        review = review_discussion(issue)
        workflow_result.discussion = review
        workflow_result.save()
        records.mkdir(parents=True, exist_ok=True)
        output = records / f"issue-{args.issue}-discussion-{datetime.now():%Y%m%d-%H%M%S-%f}.result.json"
        output.write_text(json.dumps({"issue": issue, "review": review}, ensure_ascii=False, indent=2), encoding="utf-8")
        event("讨论检查", review["reason"])
        if review["skip"]:
            event("跳过", "\n".join(review["evidence_urls"]))
            workflow_result.outcome = "skipped_discussion"
            workflow_result.save()
            return 0
        result = handle_issue(issue, args.issue, classify_issue(issue), args.classify_only,
                     interactive=args.interactive, verbose=args.verbose, project=project, context=context, discussion=review)
        return 1 if result.outcome == "failed" else 0
    except Exception as error:
        event("流程中断", f"{type(error).__name__}: {error}", style="red")
        if workflow_result:
            path = workflow_result.context.artifact_root / "workflow.result.json"
            report = read_report(path)
            if report.get("outcome") != "failed":
                report["outcome"] = "failed"
                report["error"] = {"type": type(error).__name__, "message": str(error)}
                write_report(path, report)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
