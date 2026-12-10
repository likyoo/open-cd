import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

CATEGORIES = {
    "weights": "权重加载与键名适配",
    "architecture": "模型结构与通道对齐",
    "training": "训练损失与标签处理",
    "environment": "依赖版本与运行环境",
    "general": "通用工程适配",
}

TEXT_SUFFIXES = {".json", ".txt", ".log", ".md", ".py", ".yaml", ".yml", ".cfg", ".ini"}
SOURCE_STAGES = {"workflow", "source_study", "candidate", "review", "repair"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def redact(value):
    if isinstance(value, dict):
        return {
            k: ("[REDACTED]" if re.search(r"key|token|secret|password|authorization", k, re.I) else redact(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        value = re.sub(r"(?i)(api[_-]?key|token|password|secret|authorization)(\s*[:=]\s*|\s+)[^\s,;]+", r"\1=[REDACTED]", value)
        return re.sub(r"\b(?:sk-|Bearer\s+)[A-Za-z0-9_.-]+", "[REDACTED]", value)
    return value


def normalize_category(category: str | None) -> str:
    value = str(category or "").strip().lower()
    return value if value in CATEGORIES else "general"


def normalize_apply_stages(stage: str, apply_stages: list[str] | None) -> list[str]:
    allowed = {"workflow", "source_study", "candidate", "review", "validation", "repair"}
    if apply_stages:
        cleaned = [s for s in dict.fromkeys(str(x).strip() for x in apply_stages) if s in allowed]
        if cleaned:
            if stage not in cleaned and stage in allowed:
                cleaned.append(stage)
            return cleaned
    if stage == "repair":
        return ["candidate", "repair"]
    return [stage] if stage in allowed else ["repair"]


def normalize_scope_environment(environment: dict) -> dict:
    exec_scope = environment.get("execution_scope")
    if exec_scope == "source_only":
        return {"execution_scope": "source_only"}
    return {k: v for k, v in environment.items() if k != "stage_scopes"}


class ExperienceStore:
    """Single-SKILL.md, self-contained advisory experience store (never an acceptance authority)."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        for folder in ("cases", "evidence"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"

    def write(self, path: Path, value: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(uuid4().hex + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _load_index(self) -> dict:
        if not self.index_path.is_file():
            return {"schema_version": 2, "skills": {}}
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("skills"), dict):
            raise ValueError("Corrupted experience index.json")
        return data

    def _save_index(self, data: dict) -> None:
        self.write(self.index_path, data)

    def _snapshot_evidence(self, evidence: list[Path]) -> list[dict]:
        refs: list[dict] = []
        seen: set[str] = set()
        for path in evidence:
            if not path.is_file():
                continue
            suffix = path.suffix.lower() if path.suffix else ".dat"
            if suffix in TEXT_SUFFIXES:
                raw_text = path.read_text(encoding="utf-8", errors="replace")
                payload = redact(raw_text).encode("utf-8")
            else:
                payload = path.read_bytes()
            sha = hashlib.sha256(payload).hexdigest()
            if sha in seen:
                continue
            seen.add(sha)
            relpath = f"evidence/{sha}{suffix}"
            target = self.root / relpath
            if not target.exists():
                tmp = target.with_name(uuid4().hex + ".tmp")
                tmp.write_bytes(payload)
                tmp.replace(target)
            refs.append({"relpath": relpath, "name": path.name, "sha256": sha})
        return refs

    def _resolve_evidence_path(self, ref: dict) -> Path | None:
        if ref.get("relpath"):
            return self.root / ref["relpath"]
        if ref.get("path"):
            return Path(ref["path"])
        return None

    def valid_evidence(self, refs: list[dict]) -> bool:
        if not refs:
            return False
        for ref in refs:
            path = self._resolve_evidence_path(ref)
            if path is None or not path.is_file() or digest(path) != ref.get("sha256"):
                return False
        return True

    def case(
        self,
        stage: str,
        outcome: str,
        symptoms: list[str],
        environment: dict,
        evidence: list[Path],
        details: dict,
    ) -> str:
        refs = self._snapshot_evidence(evidence)
        record = redact(
            dict(
                stage=stage,
                outcome=outcome,
                symptoms=symptoms,
                environment=environment,
                evidence=refs,
                details=details,
            )
        )
        identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        self.write(self.root / "cases" / (identity + ".json"), record | {"id": identity})
        return identity

    def draft(
        self,
        case_id: str,
        title: str,
        guidance: str,
        scope: dict,
        *,
        parent: str | None = None,
        category: str | None = None,
        apply_stages: list[str] | None = None,
        problem: str = "",
        root_cause: str = "",
        solution: str = "",
    ) -> str:
        if not re.fullmatch("[0-9a-f]{64}", case_id):
            raise ValueError("Invalid case id")
        case = json.loads((self.root / "cases" / (case_id + ".json")).read_text(encoding="utf-8"))
        exec_scope = scope.get("environment", {}).get("execution_scope")
        if scope.get("stage") != case["stage"] or not scope.get("symptoms") or exec_scope not in {"cpu", "cuda", "source_only"}:
            raise ValueError("Explicit stage, symptoms and environment scope required")
        normalized_env = normalize_scope_environment(scope["environment"])
        case_normalized_env = normalize_scope_environment(case["environment"])
        if normalized_env != case_normalized_env:
            raise ValueError("Draft scope cannot expand beyond observed case environment")
        index = self._load_index()
        if parent is not None and parent not in index["skills"]:
            raise ValueError("Parent skill version not found")
        version = uuid4().hex
        now = utc_now()
        clean_scope = {
            "stage": scope["stage"],
            "apply_stages": normalize_apply_stages(scope["stage"], apply_stages or scope.get("apply_stages")),
            "symptoms": list(dict.fromkeys(scope["symptoms"])),
            "environment": normalized_env,
        }
        entry = redact(
            {
                "version": version,
                "parent": parent,
                "case_id": case_id,
                "category": normalize_category(category),
                "title": title.strip(),
                "problem": problem.strip(),
                "root_cause": root_cause.strip(),
                "solution": solution.strip(),
                "guidance": guidance.strip(),
                "scope": clean_scope,
                "evidence": case["evidence"],
                "authority": "advisory_only",
                "state": "draft",
                "transitions": [{"state": "draft", "at": now}],
                "validation": None,
                "updated_at": now,
            }
        )
        index["skills"][version] = entry
        self._save_index(index)
        return version

    def skill(self, version: str) -> dict:
        if not re.fullmatch("[0-9a-f]{32}", version):
            raise ValueError("Invalid version")
        index = self._load_index()
        if version not in index["skills"]:
            raise KeyError(f"Unknown skill version: {version}")
        return index["skills"][version]

    def resolve_version(self, prefix: str) -> str:
        index = self._load_index()
        matches = [v for v in index["skills"] if v.startswith(prefix.strip())]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise KeyError(f"No skill version matches '{prefix}'")
        raise ValueError(f"Ambiguous skill version prefix '{prefix}': {matches}")

    def state(self, version: str) -> str:
        return self.skill(version).get("state", "draft")

    def _skill_content_hash(self, row: dict) -> str:
        core = {
            "version": row["version"],
            "case_id": row["case_id"],
            "category": row["category"],
            "title": row["title"],
            "guidance": row["guidance"],
            "scope": row["scope"],
            "evidence": row["evidence"],
        }
        return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def validated(self, version: str) -> bool:
        row = self.skill(version)
        proof = row.get("validation")
        if not isinstance(proof, dict):
            return False
        return (
            proof.get("passed") is True
            and proof.get("exit_code") == 0
            and bool(proof.get("command"))
            and proof.get("scope") == "experience_applicability_only_not_paper_acceptance"
            and proof.get("skill_sha256") == self._skill_content_hash(row)
            and proof.get("environment") == row["scope"]["environment"]
            and self.valid_evidence(proof.get("evidence", []))
        )

    def validate(self, version: str, evidence: list[Path], environment: dict, *, passed: bool, command: list[str]) -> None:
        index = self._load_index()
        row = index["skills"].get(version)
        if row is None:
            raise KeyError(f"Unknown skill version: {version}")
        normalized_env = normalize_scope_environment(environment)
        if row.get("state") != "draft" or not passed or normalized_env != row["scope"]["environment"]:
            raise ValueError("Validation must pass within exact draft scope")
        refs = self._snapshot_evidence(evidence)
        if not self.valid_evidence(row["evidence"]) or not self.valid_evidence(refs):
            raise ValueError("Missing or stale validation evidence")
        if not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError("Validation command required")
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        log_text = redact(completed.stdout + completed.stderr)
        log_bytes = log_text.encode("utf-8")
        log_sha = hashlib.sha256(log_bytes).hexdigest()
        log_relpath = f"evidence/{log_sha}.log"
        log_path = self.root / log_relpath
        if not log_path.exists():
            tmp = log_path.with_name(uuid4().hex + ".tmp")
            tmp.write_bytes(log_bytes)
            tmp.replace(log_path)
        if completed.returncode:
            raise ValueError("Experience validation command failed")
        refs.append({"relpath": log_relpath, "name": f"validation-{version[:8]}.log", "sha256": log_sha})
        row["validation"] = {
            "environment": normalized_env,
            "evidence": refs,
            "passed": True,
            "command": redact(command),
            "exit_code": completed.returncode,
            "skill_sha256": self._skill_content_hash(row),
            "scope": "experience_applicability_only_not_paper_acceptance",
        }
        now = utc_now()
        row["state"] = "scoped_validated"
        row["transitions"].append({"state": "scoped_validated", "at": now})
        row["updated_at"] = now
        self._save_index(index)

    def transition(self, version: str, state: str) -> None:
        if state not in {"draft", "scoped_validated", "active", "deprecated"}:
            raise ValueError("Unsupported lifecycle state")
        index = self._load_index()
        row = index["skills"].get(version)
        if row is None:
            raise KeyError(f"Unknown skill version: {version}")
        current = row.get("state", "draft")
        if state == "active":
            if current != "scoped_validated" or not self.validated(version):
                raise ValueError("Activation requires scoped validation")
            parent = row.get("parent")
            if parent and parent in index["skills"] and index["skills"][parent].get("state") == "active":
                now_parent = utc_now()
                index["skills"][parent]["state"] = "deprecated"
                index["skills"][parent]["superseded_by"] = version
                index["skills"][parent]["transitions"].append({"state": "deprecated", "at": now_parent})
                index["skills"][parent]["updated_at"] = now_parent
        elif state == "scoped_validated" and not self.validated(version):
            raise ValueError("Validation receipt required")
        now = utc_now()
        row["state"] = state
        row["transitions"].append({"state": state, "at": now})
        row["updated_at"] = now
        self._save_index(index)
        if state in {"active", "deprecated"}:
            self.sync_unified_skill()

    def validate_and_activate(self, version: str, evidence: list[Path], environment: dict, *, command: list[str]) -> str:
        self.validate(version, evidence, environment, passed=True, command=command)
        self.transition(version, "active")
        return version

    def active_skills(self) -> list[dict]:
        index = self._load_index()
        rows = []
        for version in sorted(index["skills"]):
            row = index["skills"][version]
            if row.get("state") == "active" and self.validated(version) and self.valid_evidence(row["evidence"]):
                rows.append(row)
        return rows

    def active_summaries(self) -> list[dict]:
        return [
            {
                "version": row["version"],
                "category": row["category"],
                "title": row["title"],
                "apply_stages": row["scope"].get("apply_stages", [row["scope"]["stage"]]),
                "problem": row.get("problem", ""),
                "solution": row.get("solution", ""),
            }
            for row in self.active_skills()
        ]

    def _env_matches(self, scope_env: dict, query_env: dict) -> bool:
        if scope_env.get("execution_scope") == "source_only":
            return True
        return all(query_env.get(k) == v for k, v in scope_env.items())

    def retrieve(self, stage: str, symptoms: list[str], environment: dict) -> list[dict]:
        found = []
        symptom_set = set(symptoms)
        for row in self.active_skills():
            scope = row["scope"]
            apply_stages = scope.get("apply_stages", [scope["stage"]])
            if stage not in apply_stages:
                continue
            proactive = stage != scope["stage"]
            if not proactive and not (set(scope["symptoms"]) <= symptom_set):
                continue
            if not self._env_matches(scope["environment"], environment):
                continue
            found.append(row)
        return found

    def sync_unified_skill(self) -> Path:
        rows = self.active_skills()
        lines = [
            "---",
            "name: opencd-integration-experience",
            'description: "Verified problem-and-solution experience for Open-CD paper integration (advisory only)."',
            "---",
            "",
            "# Open-CD 论文集成经验手册（SKILL）",
            "",
            f"> 当前生效条目：{len(rows)} 条。仅收录实际遇到、已查明根因并验证解决的问题与方法；同类问题自动合并更新，不重复堆砌。仅供工程避坑参考，不构成论文验收或收录批准。",
            "",
        ]
        if not rows:
            lines.append("_尚无已验证生效的经验条目。_")
        else:
            grouped: dict[str, list[dict]] = {}
            for row in rows:
                grouped.setdefault(normalize_category(row.get("category")), []).append(row)
            for cat_key in CATEGORIES:
                cat_rows = grouped.get(cat_key)
                if not cat_rows:
                    continue
                lines.append(f"## {CATEGORIES[cat_key]}（`{cat_key}`）")
                lines.append("")
                for idx, row in enumerate(cat_rows, 1):
                    ver = row["version"]
                    stages = ", ".join(row["scope"].get("apply_stages", [row["scope"]["stage"]]))
                    env_scope = row["scope"]["environment"].get("execution_scope", "unknown")
                    lines.append(f"### {idx}. {redact(row['title'])}")
                    lines.append("")
                    lines.append(redact(row["guidance"]).strip())
                    lines.append("")
                    lines.append(f"- 适用阶段：`{stages}` · 适用范围：`{env_scope}` · 版本：`{ver[:8]}`")
                    lines.append(f"- 证据链：[Case](cases/{row['case_id']}.json)")
                    lines.append("")
        target = self.root / "SKILL.md"
        temporary = target.with_name(uuid4().hex + ".tmp")
        temporary.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        temporary.replace(target)
        return target

    def add_manual(
        self,
        *,
        title: str,
        problem: str,
        root_cause: str,
        solution: str,
        category: str = "general",
        apply_stages: list[str] | None = None,
        guidance: str = "",
        parent: str | None = None,
        environment: dict | None = None,
    ) -> str:
        from .distill import format_guidance

        env = normalize_scope_environment(environment or {"execution_scope": "source_only"})
        note = self.root / "cases" / f"manual-{uuid4().hex}.note.json"
        self.write(
            note,
            {
                "source": "manual_cli",
                "title": title,
                "problem": problem,
                "root_cause": root_cause,
                "solution": solution,
                "created_at": utc_now(),
            },
        )
        try:
            case_id = self.case(
                "repair",
                "repair_verified",
                ["execution_failure"],
                env,
                [note],
                {"source": "manual_cli", "title": title, "problem": problem, "root_cause": root_cause, "solution": solution},
            )
            rendered = format_guidance({"problem": problem, "root_cause": root_cause, "solution": solution, "guidance": guidance})
            version = self.draft(
                case_id,
                title,
                rendered,
                {"stage": "repair", "symptoms": ["execution_failure"], "environment": env},
                parent=parent,
                category=category,
                apply_stages=apply_stages or ["candidate", "repair"],
                problem=problem,
                root_cause=root_cause,
                solution=solution,
            )
            import sys

            check_cmd = [
                sys.executable,
                "-c",
                'import json,pathlib,sys; d=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")); assert sys.argv[2] in d["skills"]',
                str(self.index_path),
                version,
            ]
            self.validate_and_activate(version, [note], env, command=check_cmd)
            return version
        finally:
            if note.exists():
                note.unlink()

    def rollback(self, version: str) -> str:
        row = self.skill(version)
        parent = row.get("parent")
        if not parent:
            raise ValueError("No prior version to restore")
        prior = self.skill(parent)
        if not self.valid_evidence(prior["evidence"]):
            raise ValueError("Prior evidence stale")
        self.transition(version, "deprecated")
        self.transition(parent, "scoped_validated")
        self.transition(parent, "active")
        return parent
