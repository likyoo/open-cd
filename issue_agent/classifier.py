"""
通过一次模型请求，将 Issue 分为 question、bug、feature_request 或 needs_info。
bug 表示待诊断的故障报告，并不表示已确认仓库代码存在缺陷。
"""

import json

from prompt_loader import load_prompt
from contracts import ClassificationResult
from dataclasses import asdict


CLASSIFICATION_PROMPT = load_prompt("classify")


def classify_issue(issue: dict) -> dict:
    # 延迟加载，确保主入口的 --help 不读取模型配置。
    import litellm
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model_name

    model_config = get_config_from_spec("mini.yaml").get("model", {})
    response = litellm.completion(
        model=get_model_name(config=model_config),
        messages=[
            {"role": "system", "content": CLASSIFICATION_PROMPT},
            {"role": "user", "content": json.dumps(issue, ensure_ascii=False)},
        ],
        **model_config.get("model_kwargs", {}),
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("分类模型没有返回文本")
    classification = json.loads(content)
    if not isinstance(classification, dict):
        raise ValueError("分类结果必须是 JSON 对象")
    if classification.get("type") not in {"question", "bug", "feature_request", "needs_info"}:
        raise ValueError("分类结果包含不支持的类型")
    reason = classification.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("分类结果缺少有效理由")
    result = {"type": classification["type"], "reason": reason}
    reply = classification.get("final_reply")
    if isinstance(reply, str) and reply.strip():
        result["final_reply"] = reply.strip()
    normalized = ClassificationResult.from_dict(classification)
    return result | {key: value for key, value in asdict(normalized).items()
                     if key in {"evidence", "missing_information", "confidence"}}
