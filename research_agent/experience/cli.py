"""CLI commands to inspect and maintain the unified SKILL.md experience store."""

import json
from pathlib import Path
from typing import Optional

import typer

from .hooks import _configured_experience_root
from .store import CATEGORIES, ExperienceStore

app = typer.Typer(help="Manage the single-SKILL.md experience library (list, add, deprecate, sync).")


def _resolve_store(root: Optional[Path], config: Optional[Path]) -> ExperienceStore:
    resolved = root.expanduser().resolve() if root is not None else _configured_experience_root(config)
    if resolved is None:
        raise typer.BadParameter(
            "Experience root not configured. Pass --root, set OPENCD_EXPERIENCE_ROOT, or add experience_root to workspace config."
        )
    return ExperienceStore(resolved)


@app.command("list")
def list_skills(
    root: Optional[Path] = typer.Option(None, help="Experience directory path."),
    config: Optional[Path] = typer.Option(None, help="Optional workspace config JSON path."),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
) -> None:
    """List currently active entries in the unified SKILL.md."""
    store = _resolve_store(root, config)
    rows = store.active_skills()
    if json_output:
        typer.echo(json.dumps({"root": str(store.root), "skill_md": str(store.root / "SKILL.md"), "skills": rows}, ensure_ascii=False, indent=2))
        return
    typer.echo(f"经验库目录：{store.root}")
    typer.echo(f"统一文档：{store.root / 'SKILL.md'}")
    typer.echo(f"生效条目：{len(rows)} 条")
    for idx, row in enumerate(rows, 1):
        cat = CATEGORIES.get(row.get("category", "general"), row.get("category", "general"))
        stages = ",".join(row["scope"].get("apply_stages", [row["scope"]["stage"]]))
        typer.echo(f"  {idx}. [{row['version'][:8]}] ({cat} | {stages}) {row['title']}")


@app.command("add")
def add_skill(
    title: str = typer.Option(..., help="Short Chinese/English title of the verified lesson."),
    problem: str = typer.Option(..., help="Observed failure symptom."),
    root_cause: str = typer.Option(..., help="Verified root cause."),
    solution: str = typer.Option(..., help="Verified fix that resolved the issue."),
    category: str = typer.Option("general", help=f"Category: {', '.join(CATEGORIES.keys())}."),
    stages: str = typer.Option("candidate,repair", help="Comma-separated apply stages."),
    guidance: str = typer.Option("", help="Optional extra engineering advice."),
    update: Optional[str] = typer.Option(None, help="Optional existing version (or prefix) to supersede."),
    root: Optional[Path] = typer.Option(None, help="Experience directory path."),
    config: Optional[Path] = typer.Option(None, help="Optional workspace config JSON path."),
) -> None:
    """Record a manually verified problem-and-solution entry into SKILL.md."""
    store = _resolve_store(root, config)
    parent = store.resolve_version(update) if update else None
    apply_stages = [item.strip() for item in stages.split(",") if item.strip()]
    version = store.add_manual(
        title=title,
        problem=problem,
        root_cause=root_cause,
        solution=solution,
        category=category,
        apply_stages=apply_stages,
        guidance=guidance,
        parent=parent,
    )
    typer.echo(json.dumps({"version": version, "parent": parent, "skill_md": str(store.root / "SKILL.md")}, ensure_ascii=False))


@app.command("deprecate")
def deprecate_skill(
    version: str = typer.Argument(..., help="Skill version ID or unique prefix."),
    root: Optional[Path] = typer.Option(None, help="Experience directory path."),
    config: Optional[Path] = typer.Option(None, help="Optional workspace config JSON path."),
) -> None:
    """Deprecate an outdated experience entry and refresh SKILL.md."""
    store = _resolve_store(root, config)
    full_version = store.resolve_version(version)
    store.transition(full_version, "deprecated")
    typer.echo(json.dumps({"deprecated": full_version, "skill_md": str(store.root / "SKILL.md")}, ensure_ascii=False))


@app.command("sync")
def sync_skill(
    root: Optional[Path] = typer.Option(None, help="Experience directory path."),
    config: Optional[Path] = typer.Option(None, help="Optional workspace config JSON path."),
) -> None:
    """Regenerate SKILL.md from index.json."""
    store = _resolve_store(root, config)
    path = store.sync_unified_skill()
    typer.echo(str(path))
