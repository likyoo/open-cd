"""Build review drafts from structured stage evidence."""

from contracts import ReplyRequest, ReplyResult, save_reply


def generate_reply(request: ReplyRequest) -> ReplyResult:
    diagnosis, repair = request.diagnosis, request.repair
    refs = []
    if diagnosis:
        refs = [diagnosis.log_ref] if diagnosis.log_ref else []
        body = diagnosis.reply_draft or "感谢反馈。目前还无法确认故障原因，请补充配置和完整报错。"
        if diagnosis.parse_status != "valid":
            body = "感谢反馈。本轮诊断结果格式校验未通过，尚不能确认故障原因，请维护者检查运行记录。"
        elif repair:
            refs.append(repair.report_path)
            if repair.status == "verified" and repair.delivery_status == "ready_for_review":
                body = "感谢反馈。我们已复现该问题，候选修复已通过本轮生成的回归脚本检查，待人工审核。"
            else:
                body = {
                    "verification_failed": "感谢反馈。我们已复现该问题，候选修复还未通过回归检查。",
                    "no_patch": "感谢反馈。我们已复现该问题，修后检查通过，但本轮没有生成可交付的补丁，仍需进一步核查。",
                    "unconfirmed": "感谢反馈。本轮未能确认故障，请补充实际使用的配置和完整报错。",
                }.get(repair.status, "感谢反馈。本轮执行或补丁交付失败，尚不能提供已验收修复，请维护者查看失败记录。")
    elif request.classification.category == "needs_info":
        missing = request.classification.missing_information
        if not missing:
            raise ValueError("NEEDS_INFO must identify issue-specific missing_information")
        body = "感谢反馈。为核查“" + str(request.context.issue.get("title", "该问题")) + "”，请补充：\n" + "\n".join(f"- {item}" for item in missing)
    else:
        body = request.classification.suggested_reply or f"感谢建议。关于“{request.context.issue.get('title', '')}”，当前评估：{request.classification.reason}。该需求尚未实施，待维护者审核。"
    return save_reply(request, body, *(refs or ["classification"]))
