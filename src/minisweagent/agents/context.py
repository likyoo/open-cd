"""Conservative evidence-backed views; never mutate the execution history."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from uuid import uuid4


@dataclass
class ContextConfig:
    enabled: bool = False
    recent_observations: int = 6
    budget_tokens: int = 16000
    compact_chars: int = 2000
    evidence_root: str | None = None

    def __post_init__(self):
        if self.recent_observations < 0 or self.budget_tokens < 1 or self.compact_chars < 200:
            raise ValueError("Invalid context retention limits")


class ContextManager:
    def __init__(self, config: ContextConfig, output_path: Path | None = None):
        self.config = config
        root = Path(config.evidence_root) if config.evidence_root else (
            output_path.parent / (output_path.name + ".evidence") if output_path else Path(".mini-context"))
        self.directory = root.resolve() / uuid4().hex
        self.records: dict[int, dict] = {}
        self.stats: list[dict] = []

    def archive(self, value: object, name: str) -> str:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / name
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)

    def record(self, messages: list[dict]) -> None:
        command = ""
        pending = []
        for index, message in enumerate(messages):
            actions = message.get("extra", {}).get("actions", [])
            if actions:
                pending = list(actions)
                command = ""
            if "returncode" not in message.get("extra", {}):
                continue
            call_id = message.get("tool_call_id") or message.get("call_id")
            matched = next((a for a in pending if a.get("tool_call_id") == call_id), None) if call_id else None
            if matched is None and pending and not call_id:
                matched = pending[0]
            command = (matched or {}).get("command", "")
            if matched is not None:
                pending.remove(matched)
            if index in self.records:
                continue
            extra = message["extra"]
            raw = json.dumps(message, ensure_ascii=False, sort_keys=True)
            self.records[index] = dict(command=command, returncode=extra.get("returncode"),
                evidence=self.archive(message, f"observation-{index:06d}.json"),
                sha256=hashlib.sha256(raw.encode()).hexdigest())

        self.archive(messages, "history.json")

    @staticmethod
    def estimate(messages: list[dict]) -> int:
        # Match the chat adapter projection. Diagnostics/raw response copies never reach the API.
        visible = [{k: v for k, v in m.items() if k != "extra"} for m in messages]
        return (len(json.dumps(visible, ensure_ascii=False).encode()) + 2) // 3

    def build(self, messages: list[dict]) -> list[dict]:
        self.record(messages)
        view = deepcopy(messages)
        recent = set(list(self.records)[-self.config.recent_observations:]) if self.config.recent_observations else set()
        counts = dict(PIN=0, KEEP=0, COMPACT=0, ARCHIVE=0)
        latest = {}
        for index, record in self.records.items():
            raw = messages[index].get("extra", {}).get("raw_output")
            if isinstance(raw, str):
                latest[(record["command"], raw)] = index
        over_budget = self.estimate(messages) > self.config.budget_tokens
        for index, message in enumerate(view):
            record = self.records.get(index)
            if record is None:
                counts["PIN"] += 1
                continue
            extra = message["extra"]
            command = record["command"]
            raw = extra.get("raw_output")
            readonly = bool(re.fullmatch(r"(?:cat|head|tail|rg|grep|ls|pwd|git (?:show|ls-files|status|rev-parse)) [^;|&<>`\n]+", command))
            readonly = readonly and not any(part in command for part in ("$", "(", ")", "--pre", "--output", "--textconv", "--ext-diff"))
            field = "output" if message.get("type") == "function_call_output" else "content"
            text = message.get(field)
            policy = "KEEP"
            if record["returncode"] != 0 or extra.get("exception_info") or extra.get("context_policy") == "PIN":
                policy = "PIN"
            elif (over_budget and readonly and index not in recent and isinstance(raw, str)
                  and latest.get((command, raw), index) > index and isinstance(text, str)
                  and len(text) > self.config.compact_chars):
                replacement = (f"[Duplicate output archived; command={command}; returncode=0; "
                               "a later complete copy is retained; "
                               f"evidence={record['evidence']}; sha256={record['sha256']}]")
                if len(replacement) < len(text):
                    policy = "ARCHIVE"
                    message[field] = replacement
                    message["extra"] = {k: v for k, v in extra.items() if k != "raw_output"}
            counts[policy] += 1
        self.stats.append(dict(before_estimated_tokens=self.estimate(messages),
                               after_estimated_tokens=self.estimate(view), policies=counts,
                               budget_exceeded=self.estimate(view) > self.config.budget_tokens,
                               estimator="api_visible_utf8_json_bytes_div_3"))
        return view

    def serialize(self) -> dict:
        return dict(evidence_directory=str(self.directory), observations=self.records, token_stats=self.stats)
