from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import typer

from .arxiv import DEFAULT_QUERY, SHANGHAI
from .discovery import discover
from .paper_workflow import integrate
from .paper_collection import review_candidate
from .paper_harness import resume_command
from .paper_batch import batch
from .repository import audit
from .workspace_cli import app as workspace_app

app = typer.Typer(help="Open-CD paper discovery, screening and single-paper integration.")


app.command()(audit)
app.command()(integrate)
app.command("review")(review_candidate)
app.command("resume")(resume_command)
app.command("batch")(batch)
app.add_typer(workspace_app, name="workspace")


@app.callback()
def main() -> None:
    pass


@app.command()
def search(
    days: int = typer.Option(365, min=1, max=3650, help="Manual discovery: last 365 days including today (Asia/Shanghai)."),
    since: Optional[str] = typer.Option(None, help="First submission date, YYYY-MM-DD (Asia/Shanghai)."),
    until: Optional[str] = typer.Option(None, help="Last submission date, YYYY-MM-DD (Asia/Shanghai)."),
    query: str = typer.Option(DEFAULT_QUERY, help="arXiv field query; a submission-date constraint is added."),
    limit: int = typer.Option(1000, min=1, max=1000),
    page_size: int = typer.Option(100, min=1, max=100),
    output: Path = typer.Option(Path("research_records"), help="Artifact directory."),
    database: Optional[Path] = typer.Option(None, help="Defaults to OUTPUT/papers.sqlite3."),
    timeout: float = typer.Option(30, min=0.1, max=120),
    retries: int = typer.Option(2, min=0, max=3),
) -> None:
    try:
        last = date.fromisoformat(until) if until else datetime.now(SHANGHAI).date()
        first = date.fromisoformat(since) if since else last - timedelta(days=days - 1)
        report = discover(output, database or output / "papers.sqlite3", query, first, last,
                          limit=limit, page_size=page_size, timeout=timeout, retries=retries)
    except Exception as error:
        typer.echo(f"Discovery failed: {type(error).__name__}: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Retrieved {report['fetched_entries']} / {report['total_results']}; unique {report['unique_papers']}; rule candidates {report['candidate_count']}")
    typer.echo(f"Index changes: {report['counts']}; truncated: {report['truncated']}")
    typer.echo(f"Result: {report['run_dir']}/result.json")
    typer.echo("Candidates await LLM screening and review; no integration or training has started.")


@app.command()
def screen(candidates: Path = typer.Argument(..., exists=True, dir_okay=False),
           output: Path = typer.Option(...), ids: Optional[Path] = typer.Option(None, help="Optional paper IDs, one per line."),
           workers: int = typer.Option(4, min=1, max=8)) -> None:
    """Assess relevance using the configured model and export a review table."""
    from .relevance import run

    run(candidates, output, ids.read_text(encoding="utf-8").split() if ids else None, workers)


if __name__ == "__main__":
    app()
