from datetime import date, datetime, timedelta
import json
from pathlib import Path
import time
from typing import Optional

import typer

from .arxiv import DEFAULT_QUERY, SHANGHAI
from .discovery import discover, write_json
from .paper_workflow import integrate, run as run_paper_workflow
from .paper_collection import review_candidate
from .paper_harness import resume_command
from .paper_batch import batch
from .repository import audit
from .experience.cli import app as experience_app
from .workspace_cli import app as workspace_app, configuration

app = typer.Typer(help="Open-CD paper discovery, screening and single-paper integration.")


from .benchmark import benchmark
app.command()(benchmark)
app.command()(audit)
app.command()(integrate)
app.command("review")(review_candidate)
app.command("resume")(resume_command)
app.command("batch")(batch)
app.add_typer(workspace_app, name="workspace")
app.add_typer(experience_app, name="experience")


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


def run_auto(
    *,
    days: int = 30,
    since: Optional[str] = None,
    until: Optional[str] = None,
    query: str = DEFAULT_QUERY,
    limit: int = 100,
    page_size: int = 100,
    max_papers: int = 0,
    workers: int = 2,
    pause_seconds: float = 2.0,
    config: Optional[Path] = None,
    output: Path = Path("research_records"),
    database: Optional[Path] = None,
    timeout: float = 30,
    retries: int = 2,
    dry_run: bool = False,
) -> dict:
    """Run arXiv discovery -> screening -> sequential single-paper integration with live terminal UI."""
    from issue_agent import terminal_ui as ui
    from .paper_terminal import show_result
    from .relevance import run as screen_run

    last = date.fromisoformat(until) if until else datetime.now(SHANGHAI).date()
    first = date.fromisoformat(since) if since else last - timedelta(days=days - 1)
    ui.event("自动抓取 · arXiv", f"时间窗口：{first.isoformat()} ~ {last.isoformat()}（上限 {limit} 篇）")
    report = discover(
        output,
        database or output / "papers.sqlite3",
        query,
        first,
        last,
        limit=limit,
        page_size=page_size,
        timeout=timeout,
        retries=retries,
    )
    run_dir = Path(report["run_dir"])
    ui.event(
        "抓取完成",
        f"获取 {report['fetched_entries']} / {report['total_results']}，去重后 {report['unique_papers']}，规则候选 {report['candidate_count']} 篇。",
    )
    candidates_path = run_dir / "candidates.json"
    if report["candidate_count"] == 0 or not candidates_path.is_file():
        summary = {"run_dir": str(run_dir), "discovered": report["candidate_count"], "selected": [], "results": []}
        write_json(run_dir / "auto-summary.json", summary)
        ui.event("流程结束", "本轮没有符合规则的候选论文。")
        return summary

    screen_dir = run_dir / "screening"
    ui.event("论文初筛", f"正在并行初筛 {report['candidate_count']} 篇候选论文（workers={workers}）…")
    rows = screen_run(candidates_path, screen_dir, None, workers, export_html=False)
    selected_rows = [row for row in rows if row["assessment"]["decision"] == "review"]
    if max_papers > 0:
        selected_rows = selected_rows[:max_papers]
    selected_ids = [f"{row['paper_id']}v{row['version']}" for row in selected_rows]
    if not selected_ids:
        summary = {"run_dir": str(run_dir), "discovered": report["candidate_count"], "selected": [], "results": []}
        write_json(run_dir / "auto-summary.json", summary)
        ui.event("初筛完成", "本轮未筛出值得进入集成验证（review）的论文。")
        return summary

    ui.event(
        f"待集成论文（{len(selected_ids)} 篇）",
        "\n".join(f"{i}. {row['paper_id']}v{row['version']} — {row['title']}" for i, row in enumerate(selected_rows, 1)),
    )
    if dry_run:
        summary = {"run_dir": str(run_dir), "discovered": report["candidate_count"], "selected": selected_ids,
                   "dry_run": True, "results": []}
        write_json(run_dir / "auto-summary.json", summary)
        ui.event("试运行结束", "已启用 --dry-run，未进入单篇集成与 GPU 验证。")
        return summary

    options = config or Path(__file__).with_name("workspace_config.local.json")
    from .experience.hooks import configure_from_workspace
    configure_from_workspace(options)
    settings = json.loads(options.read_text(encoding="utf-8")).get("experiment", {})
    cfg = configuration(config)
    assessments_path = screen_dir / "assessments.json"
    results = []
    for index, row in enumerate(selected_rows, 1):
        paper_ref = f"{row['paper_id']}v{row['version']}"
        ui.event(f"自动集成 [{index}/{len(selected_rows)}]", f"{paper_ref}\n{row['title']}", style="bright_cyan")
        try:
            result = run_paper_workflow(
                paper_ref,
                cfg,
                output,
                assessments_path,
                "default",
                settings,
                ui=ui,
                fresh=False,
            )
            show_result(ui, result)
            results.append({"paper": paper_ref, "status": result.get("status"), "directory": result.get("directory")})
        except Exception as exc:
            ui.event(f"单篇异常 [{index}/{len(selected_rows)}]", f"{paper_ref}: {type(exc).__name__}: {exc}", style="red")
            results.append({"paper": paper_ref, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        if pause_seconds > 0 and index < len(selected_rows):
            time.sleep(pause_seconds)

    summary = {"run_dir": str(run_dir), "discovered": report["candidate_count"], "selected": selected_ids, "results": results}
    write_json(run_dir / "auto-summary.json", summary)
    ui.event(
        "本轮自动集成完成",
        "\n".join(f"- {item['paper']}: {item['status']}" for item in results) + f"\n汇总：{run_dir / 'auto-summary.json'}",
        style="green",
    )
    return summary


@app.command()
def auto(
    days: int = typer.Option(30, min=1, max=3650, help="Lookback window in days (Asia/Shanghai)."),
    since: Optional[str] = typer.Option(None, help="First submission date, YYYY-MM-DD (Asia/Shanghai)."),
    until: Optional[str] = typer.Option(None, help="Last submission date, YYYY-MM-DD (Asia/Shanghai)."),
    query: str = typer.Option(DEFAULT_QUERY, help="arXiv field query."),
    limit: int = typer.Option(100, min=1, max=1000),
    page_size: int = typer.Option(100, min=1, max=100),
    max_papers: int = typer.Option(0, min=0, max=500, help="Max screened papers to integrate in one run (0 = unlimited)."),
    workers: int = typer.Option(2, min=1, max=8, help="Concurrent LLM workers during screening."),
    pause_seconds: float = typer.Option(2.0, min=0.0, max=60.0, help="Delay between papers for rate-limit safety."),
    config: Optional[Path] = typer.Option(None, help="Workspace config JSON path."),
    output: Path = typer.Option(Path("research_records"), help="Artifact directory for discovery/screening."),
    database: Optional[Path] = typer.Option(None, help="Defaults to OUTPUT/papers.sqlite3."),
    timeout: float = typer.Option(30, min=0.1, max=120),
    retries: int = typer.Option(2, min=0, max=3),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only run search and screen without integration."),
) -> None:
    """Automatically fetch arXiv papers, screen them, and integrate one by one with live UI."""
    run_auto(
        days=days,
        since=since,
        until=until,
        query=query,
        limit=limit,
        page_size=page_size,
        max_papers=max_papers,
        workers=workers,
        pause_seconds=pause_seconds,
        config=config,
        output=output,
        database=database,
        timeout=timeout,
        retries=retries,
        dry_run=dry_run,
    )


if __name__ == "__main__":
    app()
