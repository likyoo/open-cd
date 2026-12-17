from .experience import advice, record_event
from .open_checks import initialize_checks
from .task_contract import preparation
from .pair_protocol import ProtocolEvidenceMissing
"""Coordinate one selected research task; the discovery commands stay independent."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Optional
from uuid import uuid4

import requests
import typer

from .discovery import write_json
from .paper_feasibility import assess_feasibility, author_repository
from .selected_paper import select
from .workspace import WorkspaceConfig, create, task_identity, task_lock
from .workspace_cli import configuration


def run(paper: str, cfg: WorkspaceConfig, records: Path, snapshot: Path | None, variant: str, settings: dict, *, ui=None, fresh: bool = False) -> dict:
    cfg.validate()
    if fresh:
        variant = f"rerun-{uuid4().hex[:12]}"
    number, slug, _ = task_identity(paper, variant)
    with task_lock(cfg, slug + "-workflow"):
        directory = cfg.artifact_root / slug / "attempts" / uuid4().hex
        directory.mkdir(parents=True)
        state = {"task_id": f"arxiv:{number}:{variant}", "directory": str(directory),
                 "stage": "handoff", "status": "running", "fresh": fresh}
        def emit(title: str, body: object, *, style: str = "cyan", copyable: bool = False) -> None:
            if ui is not None:
                ui.event(title, body, style=style, copyable=copyable)

        emit("接收论文", paper)
        if fresh:
            emit("全新运行", f"独立方案：{variant}。重新判断、研读源码和生成候选。")

        def persist(**updates) -> None:
            stages = {"author_source": "定位作者仓库并核对版本", "feasibility": "评估 Open-CD 接入条件",
                      "source_study": "研读固定版本的实现、训练和评估入口", "workspace": "准备独立 Open-CD 工作区",
                      "candidate": "准备候选实现和对照配置", "preparation":"自动补齐源码所需数据/输入/输出适配", "validation": "审核候选并验证 GPU 实验"}
            if updates.get("stage") in stages and updates["stage"] != state["stage"]:
                emit("当前阶段", stages[updates["stage"]])
            state.update(updates)
            write_json(directory / "workflow.json", state)
        persist()
        advice('workflow',directory)
        try:
            if snapshot is None and not fresh:
                from .paper_reuse import reuse

                saved = reuse(paper, cfg, slug, variant, settings)
                if saved:
                    result, metadata = saved
                    if ui is not None:
                        ui.task_header(f"arXiv {number}v{result['version']}", metadata["title"], metadata["url"])
                    emit("复用已验收候选", f"已核对工作区、补丁和检查点。\n历史记录：{result['reused_from']}")
                    persist(stage="validation", **result)
                    return state
            emit("开始论文判断", "读取论文元数据，评估研究价值及与 Open-CD 的适配性。")
            selected = select(paper, records, directory / "metadata", snapshot, reassess=fresh)
            write_json(directory / "selected.json", asdict(selected))
            persist(version=selected.paper["version"])
            if ui is not None:
                ui.task_header(f"arXiv {number}v{selected.paper['version']}", selected.paper["title"], selected.paper["url"])
            outcome = selected.assessment["decision"]
            label = {"review": "值得深入核查", "defer": "暂缓", "uncertain": "需补证据"}[outcome]
            emit("论文判断 · " + label, selected.assessment["reason"])
            emit("方法与研究价值", selected.assessment["contribution"] + "\n" + selected.assessment["research_value"])
            emit("拟验证内容", selected.assessment["check"])
            if outcome != "review":
                persist(reason=selected.assessment["reason"])
            if outcome != "review":
                persist(status="deferred" if outcome == "defer" else "needs_evidence")
                return state
            persist(stage="author_source")
            audit = author_repository(selected, settings.get('author_repository'))
            write_json(directory / "repository.json", audit)
            if audit.get("status") == "needs_evidence":
                persist(status="needs_evidence", reason=audit["reason"])
                return state
            emit("作者源码", f"{audit['repo']}\n固定版本 {audit['commit']}")
            persist(stage="feasibility", author_commit=audit["commit"])
            judgement = assess_feasibility(selected, audit, cfg.source_root)
            write_json(directory / "feasibility.json", judgement)
            persist(status={"attempt": "candidate_requested", "needs_evidence": "needs_evidence",
                            "defer": "deferred"}[judgement["decision"]], reason=judgement["reason"])
            emit("可行性初判", judgement["reason"])
            if judgement['decision'] in {'attempt','needs_evidence'} and audit.get('commit'):
                from .source_study import study, usable
                persist(stage='source_study', status='running')
                prior = None
                for sibling in directory.parent.iterdir():
                    if sibling == directory or not (sibling / "source-study.json").is_file() or not (sibling / "source-excerpts.json").is_file():
                        continue
                    old = json.loads((sibling / "selected.json").read_text(encoding="utf-8"))
                    saved = json.loads((sibling / "source-study.json").read_text(encoding="utf-8"))
                    if not fresh and saved.get("check_contract_version") == 1 and saved.get("study_contract_version") == 2 and saved.get("decision") == "implement" and usable(saved) and old["paper"] == selected.paper and saved.get("repo") == audit["repo"] and saved.get("commit") == audit["commit"]:
                        prior = sibling
                        break
                if prior:
                    plan = json.loads((prior / "source-study.json").read_text(encoding="utf-8"))
                    shutil.copyfile(prior / "source-excerpts.json", directory / "source-excerpts.json")
                    persist(source_study_from=str(prior))
                else:
                    plan = study(selected, audit, directory, emit=emit)
                plan["paper"] = selected.paper
                plan["research_value"] = selected.assessment["research_value"]
                write_json(directory / 'source-study.json', plan)
                initialize_checks(directory)
                if plan.get('open_checks'):
                    emit('下游待验证事项', '\n'.join(f"{c['id']} [{c['resolve_at']}] {c['description']}" for c in plan['open_checks']))
                persist(status={"implement": "candidate_requested", "defer": "deferred",
                                "needs_evidence": "needs_evidence"}[plan["decision"]],
                        reason=plan.get("reason") or plan["adapter"])
                action_label = {"implement": "可尝试集成", "defer": "暂缓", "needs_evidence": "需补证据"}
                emit("源码判断 · " + action_label[plan["decision"]], state["reason"])
                emit("源码依据", "\n".join(dict.fromkeys(item["path"] for item in plan["evidence"])))
                if plan["decision"] == "implement":
                    gaps = preparation(plan, settings, directory)
                    if gaps and not settings.get('enable_preparation', True):
                        persist(stage='preparation', status='needs_evidence', failure_category='capability_or_resource_gap',
                                reason='Required data/input protocol needs preparation; see preparation.json', preparation_gaps=gaps)
                        emit('实验准备待完成', state['reason'], style='yellow')
                        return state
                    emit("候选起草方案", plan["adapter"])
                    emit("拟执行的实验与对照", plan["protocol"] + "\n" + plan["control"])
                    from .paper_candidate import generate
                    persist(stage="workspace", status="running")
                    workspace = create(cfg, paper, variant)
                    persist(workspace=workspace["workspace"], base_commit=workspace["base_commit"])
                    checkout = Path(workspace["workspace"])
                    candidate = None
                    if workspace["dirty"]:
                        from .paper_experiment import collection_fields, digest
                        from .workspace import git
                        siblings = sorted([*directory.parent.glob("*/candidate.json"),
                                           *directory.parent.glob("*/validation-*/candidate.json")],
                                          key=lambda p:p.stat().st_mtime_ns, reverse=True)
                        for candidate_record in siblings:
                            origin = candidate_record.parent
                            if origin.name.startswith("validation-"):
                                origin = origin.parent
                            previous = json.loads((origin / "workflow.json").read_text(encoding="utf-8"))
                            if (previous.get("base_commit"),previous.get("author_commit"),previous.get("version")) != (workspace["base_commit"],audit["commit"],selected.paper["version"]):
                                continue
                            saved = json.loads(candidate_record.read_text(encoding="utf-8"))
                            project = (checkout / saved["directory"]).resolve()
                            if not project.is_relative_to(checkout / "projects") or not project.is_dir():
                                continue
                            dirty = git(checkout,"status","--porcelain","--untracked-files=all").splitlines()
                            if any(not row.startswith("?? " + saved["directory"] + "/") for row in dirty):
                                continue
                            from .candidate_tree import candidate_paths
                            paths = {name:digest(f) for name,f in candidate_paths(project).items()}
                            if saved.get("source_hashes") != paths:
                                continue
                            if saved.get("pair_binding"):
                                from . import pair_adapter
                                if saved.get("adapter_digest") != digest(Path(pair_adapter.__file__)):
                                    archived = directory / "previous-generated-project"
                                    if archived.exists() or (origin / "delivery.json").exists():
                                        continue
                                    project.rename(archived)
                                    persist(previous_candidate_preserved=str(archived))
                                    break
                            delivered = origin / "delivery.json"
                            if delivered.is_file():
                                evidence = json.loads(delivered.read_text(encoding="utf-8"))
                                from .paper_reuse import validate_delivery
                                try:
                                    prior_report = validate_delivery(origin, evidence, saved, checkout, settings)
                                except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                                    emit("历史验收需更新", "旧交付未通过当前统一校验，将重新审核候选并验收。", style="yellow")
                                else:
                                    emit("复用已验收候选", origin)
                                    persist(**(evidence | collection_fields(prior_report)), reused_from=str(origin))
                                    return state
                            if saved.get("verified_author_files"):
                                import hashlib
                                snippets = json.loads((origin / "source-excerpts.json").read_text(encoding="utf-8"))
                                known = {hashlib.sha256(t.encode("utf-8")).hexdigest() for t in snippets.values()}
                                if not set(saved["verified_author_files"].values()) <= known:
                                    continue
                            if (origin / "source-excerpts.json").is_file():
                                shutil.copyfile(origin / "source-excerpts.json",directory / "source-excerpts.json")
                            candidate = saved
                            persist(candidate_from=str(origin))
                            break
                        if candidate is None and not state.get("previous_candidate_preserved"):
                            persist(status="existing_candidate_needs_review")
                            return state
                    emit("独立工作区", checkout)
                    persist(stage="candidate")
                    if candidate is None and gaps:
                        from .adaptive_workflow import prepare_candidate
                        from .official_assets import MissingEvidence
                        persist(stage='preparation', status='running')
                        try:
                            candidate = prepare_candidate(plan, checkout, directory, slug, settings, emit=emit)
                        except MissingEvidence as error:
                            persist(status='needs_evidence', failure_category='resource_gap', reason=str(error))
                            emit('准备缺少必要资源', str(error), style='yellow')
                            return state
                    if candidate is None:
                        from .selector_adapter import generate_selector, SelectorBindingUnavailable
                        try:
                            candidate = generate_selector(plan, checkout, directory, slug, settings, emit=emit)
                        except SelectorBindingUnavailable as error:
                            if settings.get('enable_preparation', True):
                                from .adaptive_workflow import prepare_candidate
                                candidate = prepare_candidate(plan, checkout, directory, slug, settings, emit=emit)
                            else:
                                persist(status='needs_evidence',reason=str(error))
                                emit('作者选择器绑定 · 待补证据',str(error),style='yellow')
                                return state
                        if candidate is None:
                            from .pair_adapter import generate_pair
                            candidate = generate_pair(plan, checkout, directory, slug, emit=emit)
                        if candidate is None:
                            candidate = generate(plan, checkout, directory, slug, emit=emit,
                                                 runtime_adapter=settings.get('enable_preparation', True), settings=settings)
                    write_json(directory / "candidate.json",candidate)
                    from .paper_delivery import delivery
                    persist(stage="validation")
                    persist(**delivery(plan, checkout, directory, slug, candidate, settings, emit=emit))
        except requests.RequestException as exc:
            persist(status="failed", error_type=type(exc).__name__, error=str(exc)[:1200],
                    reason="访问远程论文或作者资料失败。可在网络恢复后用原命令重试。")
            record_event(state['stage'],'stage_failure',directory,{'error_type':type(exc).__name__,'error':str(exc)[:1200]},['execution_failure'])
            return state
        except ProtocolEvidenceMissing as exc:
            persist(status='needs_evidence',error_type=type(exc).__name__,reason=str(exc))
            record_event(state['stage'],'stage_failure',directory,{'error_type':type(exc).__name__,'error':str(exc)},['execution_failure'])
            return state
        except Exception as exc:
            persist(status="failed", error_type=type(exc).__name__, error=str(exc)[:1200])
            record_event(state['stage'],'execution_failure' if state['stage']=='validation' else 'stage_failure',directory,
                         {'error_type':type(exc).__name__,'error':str(exc)[:1200]},['execution_failure'])
            emit("执行失败", f"{exc}\n记录：{directory}", style="red")
            raise
        return state


def integrate(paper: str = typer.Argument(..., help="Selected arXiv ID or URL"),
              snapshot: Optional[Path] = typer.Option(None, help="Upstream assessments.json"),
              variant: str = typer.Option("default"), config: Optional[Path] = typer.Option(None),
              fresh: bool = typer.Option(False, "--fresh", help="Run again with fresh assessment and an independent workspace"),
              json_output: bool = typer.Option(False, "--json", help="Print the machine-readable result")) -> None:
    """Process one paper selected by the user or by the upstream screening stage."""
    import json
    records = Path(__file__).resolve().parents[1] / "research_records"
    options = config or Path(__file__).with_name("workspace_config.local.json")
    from .experience.hooks import configure_from_workspace
    configure_from_workspace(options)
    settings = json.loads(options.read_text(encoding="utf-8")).get("experiment", {})
    ui = None
    if not json_output:
        from issue_agent import terminal_ui as ui
    if fresh and (snapshot is not None or variant != "default"):
        raise typer.BadParameter("--fresh creates its own workspace and re-runs assessment. Omit --snapshot and --variant.")
    result = run(paper, configuration(config), records, snapshot, variant, settings, ui=ui, fresh=fresh)
    if json_output:
        typer.echo(json.dumps(result, ensure_ascii=False))
    else:
        from .paper_terminal import show_result
        show_result(ui, result)
        if result["status"] == "awaiting_collection_review":
            import sys

            if sys.stdin.isatty():
                from .paper_collection import confirm

                confirm(configuration(config), Path(result.get("reused_from", result["directory"])), display=False)
    if result["status"] in {"failed","validation_failed","existing_candidate_needs_review"}:
        raise typer.Exit(1)
