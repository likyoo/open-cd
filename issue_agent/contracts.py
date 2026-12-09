"""Versioned boundaries for the existing Issue workflow; no Agent Loop dependencies."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

SCHEMA_VERSION = "1.0"
CATEGORIES = {"question", "bug", "feature_request", "needs_info"}
DIAGNOSES = {"confirmed_repo_bug", "reproduction_candidate", "environment_or_usage", "unconfirmed"}


def strings(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name} must be a list of nonempty strings")
    return value


def write_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def read_report(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("report must be an object")
    version = data.get("schema_version", "legacy")
    if version not in {"legacy", SCHEMA_VERSION}:
        raise ValueError(f"unsupported schema_version: {version}")
    return data | {"schema_version": version}


@dataclass(frozen=True)
class TaskContext:
    task_id: str
    run_id: str
    issue_number: int
    repository: str
    issue: dict
    source_root: Path
    artifact_root: Path
    task_type: str = "issue"
    source: str = "github"
    stage: str = "intake"
    base_commit: str | None = None
    workspace: Path | None = None
    artifact_refs: tuple[str, ...] = ()
    execution_policy: str = "legacy_stage_policy"

    @classmethod
    def create(cls, issue: dict, number: int, repository: str, source: Path, records: Path) -> "TaskContext":
        if number < 1 or len(repository.split("/")) != 2 or not all(repository.split("/")):
            raise ValueError("invalid repository or issue number")
        run_id = uuid4().hex
        return cls(f"github:{repository}:{number}", run_id, number, repository, issue,
                   source.resolve(), records.resolve() / f"workflow-{number}-{run_id}")


@dataclass(frozen=True)
class ClassificationResult:
    category: str
    reason: str
    evidence: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    confidence: float | None = None
    suggested_reply: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "ClassificationResult":
        if not isinstance(data, dict):
            raise ValueError("classification must be an object")
        category, reason = data.get("category", data.get("type")), data.get("reason")
        if not isinstance(category, str) or category not in CATEGORIES or not isinstance(reason, str) or not reason.strip():
            raise ValueError("invalid classification category or reason")
        confidence = data.get("confidence")
        if confidence is not None and (type(confidence) not in {int, float} or not 0 <= confidence <= 1):
            raise ValueError("confidence must be null or between 0 and 1")
        reply = data.get("suggested_reply", data.get("final_reply", ""))
        if not isinstance(reply, str):
            raise ValueError("reply must be a string")
        return cls(category, reason.strip(), strings(data.get("evidence", []), "evidence"),
                   strings(data.get("missing_information", []), "missing_information"), confidence, reply.strip())


@dataclass(frozen=True)
class DiagnosisResult:
    diagnosis_status: str
    evidence: str
    summary: str = ""
    suspected_files: list[str] = field(default_factory=list)
    reproduction_steps: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    log_ref: str = ""
    parse_status: str = "valid"
    reply_draft: str = ""

    @classmethod
    def from_text(cls, text: str, log_ref: str = "") -> "DiagnosisResult":
        try:
            last = text.strip().splitlines()[-1]
            if not last.startswith("DIAGNOSIS_RESULT: "):
                raise ValueError("missing diagnosis marker")
            data = json.loads(last[len("DIAGNOSIS_RESULT: "):])
            if not isinstance(data, dict):
                raise ValueError("diagnosis must be an object")
            status, evidence = data.get("status"), data.get("evidence")
            if not isinstance(status, str) or status not in DIAGNOSES or not isinstance(evidence, str) or not evidence.strip():
                raise ValueError("invalid diagnosis status or evidence")
            summary = data.get("summary", evidence)
            if not isinstance(summary, str):
                raise ValueError("summary must be a string")
            public = text.rpartition("<final_reply>")[2]
            reply, closing, _ = public.partition("</final_reply>")
            return cls(status, evidence.strip(), summary,
                       strings(data.get("suspected_files", []), "suspected_files"),
                       strings(data.get("reproduction_steps", []), "reproduction_steps"),
                       strings(data.get("missing_information", []), "missing_information"), log_ref, reply_draft=reply.strip() if closing else "")
        except (ValueError, IndexError) as error:
            return cls("unconfirmed", str(error), log_ref=log_ref, parse_status="invalid")


@dataclass(frozen=True)
class ExecutionRequest:
    task_id: str
    execution_id: str
    target: str
    workspace: Path
    target_commit: str | None
    policy: str
    timeout_seconds: int
    context_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionResult:
    execution_id: str
    outcome: str
    returncode: int | None = None
    output: str = ""
    error_type: str | None = None
    duration_seconds: float = 0
    log_path: str | None = None
    result_path: str | None = None
    changed_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidationResult:
    target: str
    code_version: str | None
    before: dict | None
    after: dict | None
    check_sha256: str | None
    scope: str = "generated_regression_script"
    protocol: str = "before: exit 1 + REPRODUCED_REPO_BUG; after: exit 0; same frozen script"
    reproduced: bool = False
    regression_passed: bool = False
    failed_checks: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepairRequest:
    context: TaskContext
    classification: ClassificationResult
    diagnosis: DiagnosisResult


@dataclass(frozen=True)
class RepairOutcome:
    status: str
    report_path: str
    patch_path: str | None
    validation: ValidationResult
    delivery_status: str
    changed_files: tuple[str, ...] = ()
    error: str | None = None
    next_action: str = "human_review"


@dataclass(frozen=True)
class ReplyRequest:
    context: TaskContext
    classification: ClassificationResult
    diagnosis: DiagnosisResult | None = None
    repair: RepairOutcome | None = None


@dataclass(frozen=True)
class ReplyResult:
    body: str
    draft_path: str
    basis_refs: tuple[str, ...]
    generated: bool = True
    requires_review: bool = True
    published: bool = False


@dataclass
class WorkflowResult:
    context: TaskContext
    classification: ClassificationResult | None = None
    diagnosis: DiagnosisResult | None = None
    repair: RepairOutcome | None = None
    reply: ReplyResult | None = None
    discussion: dict | None = None
    outcome: str = "running"
    error: dict | None = None

    def save(self) -> None:
        write_report(self.context.artifact_root / "workflow.result.json", {"schema_version": SCHEMA_VERSION, **asdict(self)})


def save_reply(request: ReplyRequest, body: str, *refs: str) -> ReplyResult:
    if not body.strip():
        raise ValueError("reply must not be empty")
    path = request.context.artifact_root / "reply.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body.strip(), encoding="utf-8")
    return ReplyResult(body.strip(), str(path), refs)
