"""Manual workspace lifecycle commands; never starts training."""

import json
from pathlib import Path
from typing import Optional

import typer

from .workspace import WorkspaceConfig, create, status

app = typer.Typer(help="Create and inspect per-paper Git worktrees.")


def configuration(path: Optional[Path]) -> WorkspaceConfig:
    local = Path(__file__).with_name("workspace_config.local.json")
    return WorkspaceConfig.load(path if path is not None else local if local.is_file() else None)


@app.command("create")
def create_workspace(paper_id: str = typer.Option(...), variant: str = typer.Option("default"),
                     base: Optional[str] = typer.Option(None, help="Commit/ref for a new task; defaults to HEAD."),
                     config: Optional[Path] = typer.Option(None)) -> None:
    """Prepare or reuse a worktree for an explicitly selected paper task."""
    typer.echo(json.dumps(create(configuration(config), paper_id, variant, base), ensure_ascii=False, indent=2))


@app.command("status")
def workspace_status(paper_id: str = typer.Option(...), variant: str = typer.Option("default"),
                     config: Optional[Path] = typer.Option(None)) -> None:
    typer.echo(json.dumps(status(configuration(config), paper_id, variant), ensure_ascii=False, indent=2))


@app.command("checkpoint")
def checkpoint(paper_id: str = typer.Option(...), variant: str = typer.Option("default"),
               config: Optional[Path] = typer.Option(None)) -> None:
    """Record an already committed, clean worktree HEAD for later recreation."""
    typer.echo(json.dumps(status(configuration(config), paper_id, variant, checkpoint=True), ensure_ascii=False, indent=2))
