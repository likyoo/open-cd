import hashlib
import json
import os
import sys
from pathlib import Path

from .store import ExperienceStore, SOURCE_STAGES, redact
from ..discovery import write_json


def _configured_experience_root(config_path: Path | None = None) -> Path | None:
    env_root = os.environ.get("OPENCD_EXPERIENCE_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser()
    cfg_file = config_path or Path(__file__).resolve().parent.parent / "workspace_config.local.json"
    if cfg_file.is_file():
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            return None
        raw = data.get("experience_root")
        if isinstance(raw, str) and raw.strip():
            return (cfg_file.parent / Path(raw.strip()).expanduser()).resolve()
    return None


def configure_from_workspace(config_path: Path | None = None) -> Path | None:
    resolved = _configured_experience_root(config_path)
    if resolved is not None and not os.environ.get("OPENCD_EXPERIENCE_ROOT", "").strip():
        os.environ["OPENCD_EXPERIENCE_ROOT"] = str(resolved)
    return resolved


def context(config_path: Path | None = None) -> tuple[ExperienceStore, dict] | None:
    if os.environ.get("OPENCD_EXPERIENCE_ENABLED", "1") == "0":
        return None
    root = _configured_experience_root(config_path)
    if not root:
        return None
    env = json.loads(os.environ.get("OPENCD_EXPERIENCE_ENV", '{"runtime":"unidentified"}'))
    return ExperienceStore(root), env


def attempt_root(directory: Path) -> Path:
    return next((p for p in (directory, *directory.parents) if (p / "workflow.json").is_file()), directory)


def stage_environment(environment: dict, stage: str) -> dict:
    result = {k: v for k, v in environment.items() if k != "stage_scopes"}
    scope = environment.get("stage_scopes", {}).get(
        stage,
        "source_only" if stage in SOURCE_STAGES else environment.get("execution_scope", "unidentified"),
    )
    # Unknown query scope can receive source guidance, never imply CPU/CUDA validation.
    if scope not in {"source_only", "cpu", "cuda", "unidentified"}:
        raise ValueError("Invalid stage execution scope")
    return result | {"execution_scope": scope}


def _format_advice_markdown(matches: list[dict]) -> str:
    parts = [
        "\nAdvisory experience only: recheck current source/evidence; never override approval or acceptance.",
    ]
    for index, row in enumerate(matches, 1):
        parts.append(f"\n### 经验 {index}: {redact(row['title'])}\n{redact(row['guidance']).strip()}")
    return "\n".join(parts)[:12000]


def advice(stage: str, directory: Path, symptoms: list[str] | None = None) -> str:
    root = attempt_root(directory)
    try:
        configured = context()
    except (ValueError, TypeError, OSError) as error:
        write_json(root / ('experience-query-' + stage + '.json'), {'stage': stage, 'status': 'configuration_error', 'error_type': type(error).__name__})
        return ''
    if not configured:
        write_json(root / ('experience-query-' + stage + '.json'), {'stage': stage, 'status': 'disabled', 'versions': []})
        return ""
    store, environment = configured
    root = attempt_root(directory)
    try:
        snapshot = root / "experience-snapshot.json"
        if not snapshot.exists():
            rows = store.active_skills()
            store.write(
                snapshot,
                {
                    "environment": environment,
                    "skills": rows,
                    "index_total": len(store._load_index()["skills"]),
                    "index_sha256": hashlib.sha256(store.index_path.read_bytes()).hexdigest()
                    if store.index_path.is_file()
                    else None,
                    "tool_sha256": {
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")
                    },
                },
            )
        frozen = json.loads(snapshot.read_text(encoding="utf-8"))
        if frozen["environment"] != environment:
            raise ValueError("Experience environment changed within attempt")
        query_environment = stage_environment(environment, stage)
        symptom_set = set(symptoms or ["stage_entry"])
        matches = []
        rejected = []
        for row in frozen["skills"]:
            scope = row["scope"]
            apply_stages = scope.get("apply_stages", [scope["stage"]])
            if stage not in apply_stages:
                rejected.append({'version': row['version'], 'reason': 'stage_mismatch'})
                continue
            proactive = stage != scope["stage"]
            if not proactive and not (set(scope["symptoms"]) <= symptom_set):
                rejected.append({"version": row["version"], "reason": "symptom_mismatch"})
                continue
            if not store._env_matches(scope["environment"], query_environment):
                rejected.append({"version": row["version"], "reason": "environment_mismatch"})
                continue
            if store.valid_evidence(row["evidence"]) and store.validated(row["version"]):
                matches.append(row)
            else:
                rejected.append({"version": row["version"], "reason": "invalid_evidence_or_validation"})
        guidance = _format_advice_markdown(matches) if matches else ""
        (root / ("experience-advice-" + stage + ".md")).write_text(guidance, encoding="utf-8")
        store.write(
            root / ("experience-query-" + stage + ".json"),
            dict(
                index_total=frozen.get("index_total"), snapshot_eligible=len(frozen["skills"]),
                stage=stage, status="matched" if matches else "no_match", rejected=rejected,
                guidance_sha256=hashlib.sha256(guidance.encode()).hexdigest(), guidance_chars=len(guidance),
                query_environment=query_environment,
                snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                versions=[r["version"] for r in matches],
            ),
        )
        return guidance
    except Exception as error:
        store.write(root / "experience-error.json", {"stage": stage, "error": redact(str(error))})
        return ""


def observed_execution(directory: Path) -> tuple[str, bool]:
    checkpoints = sorted((attempt_root(directory) / "checkpoints").glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
    if checkpoints and json.loads(checkpoints[-1].read_text(encoding="utf-8")).get("stage") in {
        "review_requested",
        "review_completed",
    }:
        return "source_only", False
    for path in directory.rglob("parity-report.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        if type(report.get("test_pairs")) is int and report["test_pairs"] > 0:
            return "cuda", True
    requested = any(directory.rglob("experiment-report.json"))
    for path in (attempt_root(directory) / "checkpoints").glob("*.json"):
        if json.loads(path.read_text(encoding="utf-8")).get("stage") in {
            "official_requested",
            "training_requested",
            "official_completed",
            "training_completed",
        }:
            requested = True
    return ("unknown" if requested else "source_only"), False


def record_event(
    stage: str,
    outcome: str,
    directory: Path,
    details: dict,
    symptoms: list[str] | None = None,
    *,
    extra_evidence: list[Path] | None = None,
) -> str | None:
    configured = context()
    if not configured:
        return None
    store, environment = configured
    try:
        paths = [p for p in directory.glob("*.json") if not p.name.startswith("experience-") and p.name != "workflow.json"]
        workflow = directory / "workflow.json"
        if workflow.is_file():
            content = workflow.read_bytes()
            frozen_workflow = directory / ("experience-workflow-" + hashlib.sha256(content).hexdigest() + ".json")
            if frozen_workflow.exists() and frozen_workflow.read_bytes() != content:
                raise ValueError("Immutable workflow evidence snapshot was modified")
            if not frozen_workflow.exists():
                frozen_workflow.write_bytes(content)
            paths.append(frozen_workflow)
        paths.extend(directory.glob("pair-choice-*.raw.txt"))
        if extra_evidence:
            paths.extend(p for p in extra_evidence if p.is_file())
        paths = list(dict.fromkeys(p.resolve() for p in paths if p.is_file()))
        event_stage = stage
        observed, gpu_observed = observed_execution(directory)
        if outcome == "delivery_completed" and gpu_observed:
            event_stage = "validation"
        elif stage == "validation" and observed == "source_only":
            event_stage = "review"
        event_environment = stage_environment(environment, event_stage)
        if event_stage not in SOURCE_STAGES:
            event_environment["execution_scope"] = observed
        provenance = {
            "configured_execution_scope": environment.get("execution_scope", "unidentified"),
            "observed_execution_scope": observed,
            "gpu_execution_observed": gpu_observed,
            "workflow_stage": stage,
        }
        identity = store.case(
            event_stage,
            outcome,
            symptoms or ["stage_entry"],
            event_environment,
            paths,
            details | {"provenance": provenance},
        )
        store.write(
            directory / "experience-event.json",
            {"case_id": identity, "stage": event_stage, "workflow_stage": stage, "outcome": outcome},
        )
        if os.environ.get("OPENCD_EXPERIENCE_DISTILL", "1") != "0" and outcome in {"repair_verified", "integration_verified"}:
            from .distill import distill

            version = distill(store, identity)
            if version and os.environ.get("OPENCD_EXPERIENCE_AUTO_ACTIVATE", "1") == "1" and store.state(version) == "draft":
                check_cmd = [
                    sys.executable,
                    "-c",
                    'import json,pathlib,sys; d=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")); '
                    's=d["skills"][sys.argv[2]]; assert s["title"] and s["guidance"]',
                    str(store.index_path),
                    version,
                ]
                store.validate_and_activate(version, paths, event_environment, command=check_cmd)
        return identity
    except Exception as error:
        store.write(directory / "experience-error.json", {"stage": stage, "error": redact(str(error))})
        return None
