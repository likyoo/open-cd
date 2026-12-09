"""Workflow owns aggregation; existing modules retain analysis and repair behavior."""

from dataclasses import replace
from pathlib import Path

from reply import generate_reply

from contracts import ClassificationResult, RepairRequest, ReplyRequest, TaskContext, WorkflowResult, read_report, save_reply, write_report


def finish_bug(result: WorkflowResult) -> None:
    """Aggregate completed diagnosis/repair evidence without executing another stage."""
    if result.diagnosis is None or result.classification is None:
        raise ValueError("bug reply requires classification and diagnosis")
    diagnosis, repair = result.diagnosis, result.repair
    if diagnosis.parse_status == "valid" and diagnosis.diagnosis_status in {
        "confirmed_repo_bug", "reproduction_candidate"
    } and repair is None:
        raise ValueError("repairable diagnosis requires a repair outcome before reply")
    failed_stage = None
    if diagnosis.parse_status != "valid":
        failed_stage = "diagnosis"
    elif repair and (repair.status in {"failed", "verification_failed"} or
                     (repair.status == "verified" and repair.delivery_status != "ready_for_review")):
        failed_stage = "validation" if repair.status != "failed" else "repair"
    result.context = replace(result.context, stage="reply")
    result.save()
    result.reply = generate_reply(ReplyRequest(result.context, result.classification, diagnosis, repair))
    if diagnosis.log_ref:
        path = Path(diagnosis.log_ref)
        write_report(path, read_report(path) | {"final_reply": result.reply.body})
    result.outcome = "failed" if failed_stage else "awaiting_review"
    if failed_stage:
        result.error = {"type": "stage_failed", "stage": failed_stage,
                        "message": (repair.error or repair.status) if repair else diagnosis.evidence}
    result.context = replace(result.context, stage=failed_stage or "review")
    result.save()


def handle_issue(context: TaskContext, classification: dict | ClassificationResult, *, classify_only: bool = False,
                 discussion: dict | None = None, **options) -> WorkflowResult:
    result = WorkflowResult(context, discussion=discussion)
    result.save()
    try:
        classified = classification if isinstance(classification, ClassificationResult) else ClassificationResult.from_dict(classification)
        result.classification = classified
        result.context = replace(context, stage="classified")
        result.save()
        if classify_only:
            result.outcome = "classified"
        elif classified.category == "question":
            from question import answer_issue

            result.context = replace(context, stage="analysis")
            result.save()
            result.reply = answer_issue(context.issue, context.issue_number, context=result.context, classification=classified, **options)
            result.outcome = "awaiting_review"
        elif classified.category == "bug":
            from bug import diagnose_issue

            result.context = replace(context, stage="diagnosis")
            result.save()
            result.diagnosis = diagnose_issue(context.issue, context.issue_number, context=result.context,
                                              classification=classified, **options)
            result.save()
            if result.diagnosis.parse_status == "valid" and result.diagnosis.diagnosis_status in {
                "confirmed_repo_bug", "reproduction_candidate"
            }:
                from repair import repair_request

                result.context = replace(result.context, stage="repair")
                result.save()
                result.repair = repair_request(RepairRequest(result.context, classified, result.diagnosis),
                                               project=options.get("project"))
                result.save()
            finish_bug(result)
        else:
            result.reply = generate_reply(ReplyRequest(context, classified))
            result.outcome = "awaiting_review"
        if result.outcome != "failed":
            result.context = replace(result.context, stage="classified" if classify_only else "review")
        result.save()
        return result
    except Exception as error:
        result.outcome = "failed"
        result.error = {"type": type(error).__name__, "message": str(error), "stage": result.context.stage}
        if result.classification and result.reply is None:
            result.reply = save_reply(ReplyRequest(context, result.classification, result.diagnosis, result.repair),
                                      "感谢反馈。本轮处理未能完成，问题仍需维护者进一步检查。", "workflow.error")
        result.save()
        raise
