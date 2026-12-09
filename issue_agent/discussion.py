"""分类前评估完整讨论，记录已解决或已有明确答复的依据。"""

import json

from prompt_loader import load_prompt


def review_discussion(issue: dict) -> dict:
    import litellm
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model_name

    if not issue.get("comments"):
        return {"skip": False, "reason": "没有历史评论", "evidence_urls": []}
    config = get_config_from_spec("mini.yaml").get("model", {})
    response = litellm.completion(
        model=get_model_name(config=config),
        messages=[
            {"role": "system", "content": (
                load_prompt("discussion")
            )},
            {"role": "user", "content": json.dumps(issue, ensure_ascii=False)},
        ],
        **config.get("model_kwargs", {}),
    )
    result = json.loads(response.choices[0].message.content or "")
    urls = {comment["url"] for comment in issue["comments"]}
    if (not isinstance(result, dict) or type(result.get("skip")) is not bool
            or not isinstance(result.get("reason"), str) or not result["reason"].strip()
            or not isinstance(result.get("evidence_urls"), list)
            or any(url not in urls for url in result["evidence_urls"])
            or (result["skip"] and not result["evidence_urls"])):
        raise ValueError("讨论检查结果无效，停止本次处理")
    return result
