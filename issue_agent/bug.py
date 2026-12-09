"""Diagnose an Issue; workflow decides whether to repair or reply."""

from contracts import ClassificationResult, DiagnosisResult, TaskContext
from mini_runner import run_readonly_task
from project_settings import ProjectConfig, load_project_config
from prompt_loader import load_prompt


def diagnose_issue(issue: dict, number: int, *, project: ProjectConfig | None = None,
                   context: TaskContext | None = None, classification: ClassificationResult | None = None,
                   **options: bool) -> DiagnosisResult:
    project = project or load_project_config()
    stage = run_readonly_task(
        issue,
        number,
        "diagnosis",
        load_prompt("diagnose"),
        project=project,
        context=context,
        classification=classification,
        **options,
    )

    final = stage.final_text
    diagnosis = DiagnosisResult.from_text(final, str(stage.trajectory_path))
    if diagnosis.parse_status == "invalid":
        stage = run_readonly_task(issue, number, "diagnosis-retry",
                                  load_prompt("diagnose") + "\n上一轮结果格式无效，请严格输出规定 JSON 末行。",
                                  project=project, context=context, classification=classification, **options)
        final = stage.final_text
        diagnosis = DiagnosisResult.from_text(final, str(stage.trajectory_path))
    return diagnosis


def read_diagnosis(final: str) -> tuple[str, str]:
    result = DiagnosisResult.from_text(final)
    return result.diagnosis_status, result.evidence
