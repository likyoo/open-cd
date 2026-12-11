"""Regression tests for server compatibility fixes, verified-solution experience layer, and auto CLI."""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from research_agent.experience.distill import format_guidance
from research_agent.experience.hooks import advice, record_event
from research_agent.experience.store import ExperienceStore
from research_agent.official_assets import MissingEvidence, _hf_endpoint, citations, drive_checkpoint_asset
from research_agent.official_runner import load_checkpoint
from research_agent.paper_delivery import _collect_verified_repairs
from research_agent.repository import fetch_source


def test_fetch_source_github_token_and_rate_limit_backoff():
    calls = []

    class FakeResponse:
        def __init__(self, status_code=200, headers=None):
            self.status_code = status_code
            self.headers = headers or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def fake_get(url, timeout=30, **kwargs):
        calls.append((url, kwargs.get("headers") or {}))
        if len(calls) == 1:
            return FakeResponse(403, {"Retry-After": "1", "X-RateLimit-Remaining": "0"})
        return FakeResponse(200)

    sleeps = []
    with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "ghp_test_token_123"}), \
         mock.patch("research_agent.repository.requests.get", side_effect=fake_get), \
         mock.patch("research_agent.repository.time.sleep", side_effect=sleeps.append):
        resp = fetch_source("https://api.github.com/repos/likyoo/open-cd/commits/HEAD")
        assert resp.status_code == 200
        assert len(calls) == 2
        assert calls[0][1]["Authorization"] == "Bearer ghp_test_token_123"
        assert calls[0][1]["Accept"] == "application/vnd.github+json"
        assert sleeps == [1.0]

        # Must never leak GitHub token to non-API hosts
        calls.clear()
        fetch_source("https://raw.githubusercontent.com/likyoo/open-cd/main/README.md")
        assert "Authorization" not in calls[0][1]


def test_drive_direct_url_and_hf_endpoint():
    asset = drive_checkpoint_asset("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view")
    assert asset is not None
    assert asset["url"] == "https://drive.usercontent.google.com/download?id=1AbCdEfGhIjKlMnOp&export=download&confirm=t"

    asset_no_view = drive_checkpoint_asset("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp")
    assert asset_no_view is not None
    assert asset_no_view["url"] == asset["url"]

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("HF_ENDPOINT", None)
        assert _hf_endpoint() == "https://huggingface.co"
    with mock.patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.com/"}):
        assert _hf_endpoint() == "https://hf-mirror.com"

    # Multi-line indented / CRLF verbatim source quotes must be accepted, while altered quotes remain rejected
    src = "    temp_img1 = TF.normalize(temp_img1, mean=[0.44, 0.44, 0.37])   \r\n        temp_img2 = TF.normalize(temp_img2, mean=[0.34, 0.33, 0.28])\r\n"
    quote = "temp_img1 = TF.normalize(temp_img1, mean=[0.44, 0.44, 0.37])\ntemp_img2 = TF.normalize(temp_img2, mean=[0.34, 0.33, 0.28])"
    refs = {f: {"path": "cal_acc.py", "quote": quote} for f in ("checkpoint", "constructor", "normalization", "prediction")}
    citations({"evidence": refs}, {"cal_acc.py": src})
    bad_refs = dict(refs, normalization={"path": "cal_acc.py", "quote": "temp_img1 = TF.normalize(temp_img1, mean=[0.99, 0.99, 0.99])"})
    try:
        citations({"evidence": bad_refs}, {"cal_acc.py": src})
        raise AssertionError("Fabricated normalization quote should be rejected")
    except MissingEvidence:
        pass


def test_load_checkpoint_pytorch20_and_pytorch24_compat():
    load_calls = []

    class FakeTorch20:
        class serialization:
            pass  # no safe_globals

        @staticmethod
        def load(path, map_location="cpu", weights_only=True):
            load_calls.append((path, map_location, weights_only))
            return {"ok": "pt20"}

    class FakeCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeTorch24:
        class serialization:
            @staticmethod
            def safe_globals(items):
                assert len(items) == 4
                return FakeCtx()

        @staticmethod
        def load(path, map_location="cpu", weights_only=True):
            load_calls.append((path, map_location, weights_only))
            return {"ok": "pt24"}

    fake_np = SimpleNamespace(
        core=SimpleNamespace(multiarray=SimpleNamespace(scalar=object)),
        dtype=lambda x=None: object,
    )
    with mock.patch.dict(sys.modules, {"torch": FakeTorch20, "numpy": fake_np}):
        assert load_checkpoint("model.pth") == {"ok": "pt20"}
        assert load_calls[-1] == ("model.pth", "cpu", False)

    with mock.patch.dict(sys.modules, {"torch": FakeTorch24, "numpy": fake_np}):
        assert load_checkpoint("model.pth") == {"ok": "pt24"}
        assert load_calls[-1] == ("model.pth", "cpu", True)


def test_official_runner_loads_via_spec_from_file_location():
    import importlib.util

    runner_path = ROOT / "research_agent" / "official_runner.py"
    spec = importlib.util.spec_from_file_location("standalone_official_runner", runner_path)
    mod = importlib.util.module_from_spec(spec)
    # Simulate verify_model_training.py loading official_runner.py without research_agent on sys.path
    saved = [p for p in sys.path if Path(p).resolve() == runner_path.parent.resolve()]
    with mock.patch.object(sys, "path", [p for p in sys.path if p not in saved]):
        spec.loader.exec_module(mod)
    assert callable(mod.load_pair) and callable(mod.load_label)


def test_experience_distills_only_verified_repairs_and_maintains_unified_skill():
    import shutil

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        exp_root = root / "experience"
        attempt = root / "attempt-1"
        val1 = attempt / "validation-1"
        val2 = attempt / "validation-2"
        val1.mkdir(parents=True)
        val2.mkdir(parents=True)
        (attempt / "workflow.json").write_text(json.dumps({"stage": "validation"}), encoding="utf-8")
        (val1 / "repair-request.json").write_text(json.dumps({"findings": ["ImportError: missing timm shim"]}), encoding="utf-8")
        (val1 / "repair-proposal.json").write_text(json.dumps({"reason": "Add timm fallback import", "changes": {"backbone.py": "import torch"}}), encoding="utf-8")
        (val1 / "repair-receipt.json").write_text(json.dumps({"policy": "imports-only-v1", "reason": "Add timm fallback import", "changed_files": ["backbone.py"]}), encoding="utf-8")
        (val2 / "experiment-report.json").write_text(json.dumps({"engineering_validation": "passed"}), encoding="utf-8")

        history, evidence = _collect_verified_repairs(attempt)
        assert len(history) == 1
        assert history[0]["receipt"]["changed_files"] == ["backbone.py"]
        assert len(evidence) == 3

        distill_calls = []

        def fake_distill(store, case_id):
            distill_calls.append(case_id)
            case = json.loads((store.root / "cases" / f"{case_id}.json").read_text(encoding="utf-8"))
            existing = store.active_summaries()
            # 2nd call simulates merging/updating the 1st skill; 3rd call creates a new category entry
            parent = existing[0]["version"] if len(distill_calls) == 2 and existing else None
            category = "weights" if len(distill_calls) == 3 else "architecture"
            guidance = format_guidance({
                "problem": f"Failure #{len(distill_calls)}: missing import",
                "root_cause": "Adapter omitted required top-level import",
                "solution": f"Add the verified top-level import in backbone.py (v{len(distill_calls)})",
            })
            return store.draft(
                case_id,
                f"Fix #{len(distill_calls)}: Adapter Import",
                guidance,
                {"stage": case["stage"], "symptoms": case["symptoms"], "environment": case["environment"]},
                parent=parent,
                category=category,
                apply_stages=["candidate", "repair"],
                problem=f"Failure #{len(distill_calls)}",
                root_cause="Missing import",
                solution=f"Add import v{len(distill_calls)}",
            )

        env = {
            "OPENCD_EXPERIENCE_ROOT": str(exp_root),
            "OPENCD_EXPERIENCE_DISTILL": "1",
            "OPENCD_EXPERIENCE_AUTO_ACTIVATE": "1",
            "OPENCD_EXPERIENCE_ENV": json.dumps({"runtime": "xjtu-4090", "execution_scope": "cuda"}),
        }
        with mock.patch.dict(os.environ, env), \
             mock.patch("research_agent.experience.distill.distill", side_effect=fake_distill):
            store = ExperienceStore(exp_root)
            # 1. Unresolved failure must NOT distill a skill
            record_event("repair", "execution_failure", val1, {"feedback": ["ImportError"]}, ["execution_failure"])
            assert distill_calls == []
            assert store.active_skills() == []

            # 2. Smooth delivery without repair must NOT distill a skill
            record_event("review", "delivery_completed", val2, {"status": "passed"}, ["stage_entry"])
            assert distill_calls == []
            assert store.active_skills() == []

            # 3. Verified repair MUST distill, activate, write single SKILL.md (no skill_versions/ clutter)
            record_event("repair", "repair_verified", val2,
                         {"problems_and_solutions": history, "delivery": {"status": "passed"}},
                         ["execution_failure"], extra_evidence=evidence)
            assert len(distill_calls) == 1
            assert not (exp_root / "skill_versions").exists()
            unified = exp_root / "SKILL.md"
            assert unified.is_file()
            skill_text = unified.read_text(encoding="utf-8")
            assert "当前生效条目：1 条" in skill_text
            assert "问题现象" in skill_text and "根因" in skill_text and "已验证的解决方法" in skill_text

            # 4. Deleting original attempt directory must NOT invalidate self-contained evidence
            shutil.rmtree(attempt)
            assert len(store.active_skills()) == 1

            # 5. Proactive recall during 'candidate' stage on a DIFFERENT machine runtime must work!
            attempt2 = root / "attempt-2"
            attempt2.mkdir()
            (attempt2 / "workflow.json").write_text(json.dumps({"stage": "candidate"}), encoding="utf-8")
            other_machine_env = env | {"OPENCD_EXPERIENCE_ENV": json.dumps({"runtime": "local-win", "execution_scope": "cuda"})}
            with mock.patch.dict(os.environ, other_machine_env):
                candidate_hint = advice("candidate", attempt2)
                assert "Fix #1: Adapter Import" in candidate_hint
                assert "已验证的解决方法" in candidate_hint
                repair_hint = advice("repair", attempt2, ["execution_failure"])
                assert "Fix #1: Adapter Import" in repair_hint

            # 6. Merging/updating an existing skill supersedes the old version (still 1 active entry)
            val3 = root / "attempt-3" / "validation-1"
            val3.mkdir(parents=True)
            (val3 / "experiment-report.json").write_text(json.dumps({"engineering_validation": "passed"}), encoding="utf-8")
            record_event("repair", "repair_verified", val3,
                         {"problems_and_solutions": history, "delivery": {"status": "passed", "round": 2}},
                         ["execution_failure"])
            assert len(distill_calls) == 2
            skill_text_2 = unified.read_text(encoding="utf-8")
            assert "当前生效条目：1 条" in skill_text_2
            assert "Fix #2: Adapter Import" in skill_text_2
            assert "Fix #1: Adapter Import" not in skill_text_2

            # 7. Distinct problem class adds a 2nd entry under its category, and manual add/deprecate work
            record_event("repair", "repair_verified", val3,
                         {"problems_and_solutions": history, "delivery": {"status": "passed", "round": 3}},
                         ["execution_failure"])
            assert len(distill_calls) == 3
            assert "当前生效条目：2 条" in unified.read_text(encoding="utf-8")

            manual_ver = store.add_manual(
                title="PyTorch 2.0 兼容 torch.load",
                problem="AttributeError: safe_globals",
                root_cause="PyTorch 2.0 无 safe_globals",
                solution="判断 hasattr(torch.serialization, 'safe_globals') 后回退",
                category="environment",
            )
            assert "当前生效条目：3 条" in unified.read_text(encoding="utf-8")
            store.transition(manual_ver, "deprecated")
            assert "当前生效条目：2 条" in unified.read_text(encoding="utf-8")


def test_run_auto_chains_search_screen_and_live_ui_integrate():
    from research_agent import __main__ as cli_main

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        run_dir = root / "run1"
        run_dir.mkdir()
        (run_dir / "candidates.json").write_text("[]", encoding="utf-8")
        cfg_file = root / "ws.json"
        cfg_file.write_text(json.dumps({"experiment": {"entry": "e.py"}}), encoding="utf-8")

        workflow_calls = []

        def fake_discover(*args, **kwargs):
            return {
                "run_dir": str(run_dir),
                "fetched_entries": 3,
                "total_results": 3,
                "unique_papers": 3,
                "candidate_count": 3,
            }

        def fake_screen(candidates, output, ids, workers, export_html=True):
            output.mkdir(parents=True, exist_ok=True)
            (output / "assessments.json").write_text("{}", encoding="utf-8")
            return [
                {"paper_id": "2403.17909", "version": 1, "title": "Paper A", "assessment": {"decision": "review"}},
                {"paper_id": "2212.01287", "version": 1, "title": "Paper B", "assessment": {"decision": "review"}},
                {"paper_id": "2410.11580", "version": 1, "title": "Paper C", "assessment": {"decision": "defer"}},
            ]

        def fake_workflow(paper, cfg, records, snapshot, variant, settings, *, ui=None, fresh=False):
            workflow_calls.append((paper, ui is not None, snapshot.name))
            if paper.startswith("2403"):
                raise RuntimeError("simulated error on first paper")
            return {"status": "awaiting_collection_review", "directory": str(root / "attempt-b")}

        fake_ui = SimpleNamespace(event=lambda *a, **k: None)
        with mock.patch("research_agent.__main__.discover", side_effect=fake_discover), \
             mock.patch("research_agent.relevance.run", side_effect=fake_screen), \
             mock.patch("research_agent.__main__.run_paper_workflow", side_effect=fake_workflow), \
             mock.patch("research_agent.__main__.configuration", return_value=object()), \
             mock.patch("research_agent.paper_terminal.show_result", lambda *a, **k: None), \
             mock.patch("issue_agent.terminal_ui.event", fake_ui.event):
            summary = cli_main.run_auto(
                days=7,
                max_papers=2,
                pause_seconds=0,
                config=cfg_file,
                output=root,
            )

        assert summary["selected"] == ["2403.17909v1", "2212.01287v1"]
        assert len(workflow_calls) == 2
        assert all(has_ui for _, has_ui, _ in workflow_calls)
        assert all(snap == "assessments.json" for _, _, snap in workflow_calls)
        assert summary["results"][0]["status"] == "failed"
        assert summary["results"][1]["status"] == "awaiting_collection_review"
        assert (run_dir / "auto-summary.json").is_file()


def test_resume_command_uses_live_ui_by_default_and_supports_json():
    from research_agent.paper_harness import resume_command

    seen = []

    def fake_resume(run, config=None, *, emit=None):
        seen.append(emit is not None)
        if emit:
            emit("测试阶段", "ok")
        return {"status": "awaiting_collection_review", "directory": str(run)}

    events = []
    shown = []
    echoed = []
    with mock.patch("research_agent.paper_harness.resume_attempt", side_effect=fake_resume), \
         mock.patch("issue_agent.terminal_ui.event", side_effect=lambda *a, **k: events.append(a[0])), \
         mock.patch("research_agent.paper_terminal.show_result", side_effect=lambda ui, res: shown.append(res["status"])), \
         mock.patch("research_agent.paper_harness.typer.echo", side_effect=echoed.append):
        resume_command(Path("dummy"), config=None, json_output=False)
        assert seen == [True]
        assert "断点续跑" in events and "测试阶段" in events
        assert shown == ["awaiting_collection_review"]
        assert echoed == []

        resume_command(Path("dummy"), config=None, json_output=True)
        assert seen == [True, False]
        assert json.loads(echoed[0])["status"] == "awaiting_collection_review"


def test_author_repository_discovers_from_project_page_and_arxiv_comments():
    from research_agent.paper_feasibility import author_repository
    from research_agent.selected_paper import SelectedPaper

    # Case 1: Abstract has a github.io project page linking to the GitHub repo
    selected = SelectedPaper(
        paper={
            "paper_id": "2611.99999",
            "version": 1,
            "title": "Demo Change Detection",
            "abstract": "Project page: https://demo-author.github.io/demo-cd/.",
            "url": "https://arxiv.org/abs/2611.99999v1",
        },
        assessment={"decision": "review"},
        metadata_source="https://arxiv.org/abs/2611.99999v1",
        assessment_source="test",
    )

    def fake_fetch(url, timeout=15, **kwargs):
        if "demo-author.github.io" in url:
            return SimpleNamespace(text='<a href="https://github.com/demo-author/demo-cd.git">Code</a>')
        if url.endswith("/readme.md"):
            return SimpleNamespace(text="# Demo Change Detection\nOfficial code.")
        raise AssertionError(f"Unexpected URL {url}")

    with mock.patch("research_agent.paper_feasibility.fetch_source", side_effect=fake_fetch), \
         mock.patch("research_agent.paper_feasibility.inspect_repository", return_value={"repo": "demo-author/demo-cd", "commit": "a" * 40, "files": ["readme.md"]}) as inspect_mock:
        audit = author_repository(selected)
        assert audit["repo"] == "demo-author/demo-cd"
        assert audit["provenance"] == "https://demo-author.github.io/demo-cd/"
        inspect_mock.assert_called_once_with("demo-author/demo-cd")

    # Case 2: Abstract has no link, arXiv /abs/ Comments has GitHub repo, README identifies by arXiv ID
    selected_abs = SelectedPaper(
        paper={
            "paper_id": "2611.88888",
            "version": 1,
            "title": "Another CD Paper",
            "abstract": "We propose a novel change detection method.",
            "url": "https://arxiv.org/abs/2611.88888v1",
        },
        assessment={"decision": "review"},
        metadata_source="https://arxiv.org/abs/2611.88888v1",
        assessment_source="test",
    )

    def fake_fetch_abs(url, timeout=15, **kwargs):
        if url == "https://arxiv.org/abs/2611.88888v1":
            return SimpleNamespace(text='<tr><td class="tablecell comments mathjax">Code: https://github.com/lab-cd/another-cd</td></tr>')
        raise AssertionError(f"Unexpected URL {url}")

    with mock.patch("research_agent.paper_feasibility.fetch_source", side_effect=fake_fetch_abs), \
         mock.patch("research_agent.paper_feasibility.inspect_repository", return_value={"repo": "lab-cd/another-cd", "commit": "b" * 40, "files": ["README.md"]}):
        audit2 = author_repository(selected_abs)
        assert audit2["repo"] == "lab-cd/another-cd"
        assert audit2["provenance"] == "https://arxiv.org/abs/2611.88888v1"


    # Case 3: First README is generic, second README_EN.md identifies the paper
    def fake_fetch_two_readmes(url, timeout=15, **kwargs):
        if "demo-author.github.io" in url:
            return SimpleNamespace(text='<a href="https://github.com/demo-author/demo-cd">Code</a>')
        if url.endswith("/README.md"):
            return SimpleNamespace(text="# Welcome\nSee README_EN.md")
        if url.endswith("/README_EN.md"):
            return SimpleNamespace(text="# Demo Change Detection\nOfficial implementation.")
        raise AssertionError(f"Unexpected URL {url}")

    with mock.patch("research_agent.paper_feasibility.fetch_source", side_effect=fake_fetch_two_readmes), \
         mock.patch("research_agent.paper_feasibility.inspect_repository", return_value={"repo": "demo-author/demo-cd", "commit": "c" * 40, "files": ["README.md", "README_EN.md"]}):
        audit3 = author_repository(selected)
        assert audit3["repo"] == "demo-author/demo-cd"

    # Case 4: All README requests fail with network error -> discovery_status must be network_error, not ambiguous
    def fake_fetch_readme_net_err(url, timeout=15, **kwargs):
        if "demo-author.github.io" in url:
            return SimpleNamespace(text='<a href="https://github.com/demo-author/demo-cd">Code</a>')
        raise requests.ConnectionError("connection reset")

    with mock.patch("research_agent.paper_feasibility.fetch_source", side_effect=fake_fetch_readme_net_err), \
         mock.patch("research_agent.paper_feasibility.inspect_repository", return_value={"repo": "demo-author/demo-cd", "commit": "d" * 40, "files": ["README.md"]}):
        audit4 = author_repository(selected)
        assert audit4["status"] == "needs_evidence"
        assert audit4["discovery_status"] == "network_error"


def test_resolve_delivery_checks_closes_verified_runtime_checks_and_blocks_unverified():
    from research_agent.discovery import write_json
    from research_agent.open_checks import initialize_checks, require_closed_checks, resolve_delivery_checks
    from research_agent.paper_experiment import digest

    with tempfile.TemporaryDirectory() as tmp:
        attempt = Path(tmp)
        run = attempt / "validation-1"
        (run / "official-parity").mkdir(parents=True)
        (run / "training-function").mkdir(parents=True)
        official_path = run / "official-parity" / "parity-report.json"
        training_path = run / "training-function" / "training-function-report.json"
        write_json(official_path, {"author_checkpoint_equivalence": "passed"})
        write_json(training_path, {"training_function_validation": "passed"})
        valid_outcomes = {
            "candidate": {"updates": 20, "counts": {"train": 712, "val": 1024, "test": 2048}, "metrics": {"mIoU": 80.0}},
            "control": {"updates": 20, "counts": {"train": 712, "val": 1024, "test": 2048}, "metrics": {"mIoU": 79.0}},
        }
        write_json(run / "experiment-report.json", {"engineering_validation": "passed", "outcomes": valid_outcomes})

        hashes = {"candidate.py": "abc123"}
        plan = {
            "decision": "implement",
            "check_contract_version": 1,
            "open_checks": [
                {"id": "c1", "type": "asset_compatibility", "required": True, "resolve_at": "validation",
                 "description": "Verify official checkpoint parity", "expected_evidence": "parity-report.json"},
                {"id": "c2", "type": "training_validation", "required": True, "resolve_at": "training",
                 "description": "Verify training and resume", "expected_evidence": "training-function-report.json"},
                {"id": "c3", "type": "matched_control", "required": True, "resolve_at": "experiment",
                 "description": "Run candidate and random control", "expected_evidence": "experiment-report.json"},
            ],
            "blockers": [],
            "scope_notes": [],
        }
        write_json(attempt / "source-study.json", plan)
        initialize_checks(attempt)

        report = {
            "source_hashes": hashes,
            "engineering_validation": "passed",
            "training_function_validation": "passed",
            "training_function_report": str(training_path),
            "training_function_report_sha256": digest(training_path),
            "outcomes": valid_outcomes,
        }
        parity = {
            "author_checkpoint_equivalence": "passed",
            "author_checkpoint_report": str(official_path),
            "author_checkpoint_report_sha256": digest(official_path),
        }
        resolve_delivery_checks(attempt, run, report, parity)
        require_closed_checks(attempt, hashes)

        # Tampering with the real raw official parity report must reopen/fail the gate
        official_path.write_text('{"tampered": true}', encoding="utf-8")
        try:
            require_closed_checks(attempt, hashes)
        except ValueError as err:
            assert "artifact changed" in str(err)
        else:
            raise AssertionError("Tampering with official parity report must fail require_closed_checks")
        write_json(official_path, {"author_checkpoint_equivalence": "passed"})

        # Counterexample: matched_control with unequal updates (10 vs 999) must NOT close c3
        bad_report = dict(report, outcomes={
            "candidate": {"updates": 10, "counts": {"train": 712}, "metrics": {"mIoU": 80.0}},
            "control": {"updates": 999, "counts": {"train": 712}, "metrics": {"mIoU": 79.0}},
        })
        (attempt / "open-checks.json").unlink()
        initialize_checks(attempt)
        resolve_delivery_checks(attempt, run, bad_report, parity)
        try:
            require_closed_checks(attempt, hashes)
        except ValueError as err:
            assert "c3" in str(err)
        else:
            raise AssertionError("Unequal candidate/control updates must not close matched_control")

        # Counterexample: missing author_checkpoint_report path must NOT fall back to experiment-report.json
        (attempt / "open-checks.json").unlink()
        initialize_checks(attempt)
        resolve_delivery_checks(attempt, run, report, {"author_checkpoint_equivalence": "passed"})
        try:
            require_closed_checks(attempt, hashes)
        except ValueError as err:
            assert "c1" in str(err)
        else:
            raise AssertionError("Missing author_checkpoint_report must not close asset_compatibility")

        # Selector papers (method_type=training_data_selection) close asset_compatibility & training_validation via verified logs + experiment-report.json
        (run / "candidate").mkdir(parents=True, exist_ok=True)
        (run / "control").mkdir(parents=True, exist_ok=True)
        (run / "candidate" / "check.log").write_text("[DCA] N=7120 mu_cr=0.0459\n", encoding="utf-8")
        (run / "candidate" / "train.log").write_text("Iter(train) [356/356]\n", encoding="utf-8")
        (run / "control" / "train.log").write_text("Iter(train) [356/356]\n", encoding="utf-8")
        selector_plan = {
            "decision": "implement",
            "check_contract_version": 1,
            "open_checks": [
                {"id": "chk-asset-encoder", "type": "asset_compatibility", "required": True, "resolve_at": "assets",
                 "description": "Verify ResNet-18 feature encoder runs on LEVIR-CD", "expected_evidence": "check.log"},
                {"id": "chk-training-validation", "type": "training_validation", "required": True, "resolve_at": "training",
                 "description": "Verify 1-epoch training on selected and random subsets", "expected_evidence": "train.log"},
            ],
            "blockers": [],
            "scope_notes": [],
        }
        (attempt / "open-checks.json").unlink()
        write_json(attempt / "source-study.json", selector_plan)
        initialize_checks(attempt)
        selector_report = {
            "method_type": "training_data_selection",
            "source_hashes": hashes,
            "engineering_validation": "passed",
            "outcomes": valid_outcomes,
        }
        resolve_delivery_checks(attempt, run, selector_report, {})
        require_closed_checks(attempt, hashes)

        # Unverified custom check type must still stay open and block acceptance
        plan["open_checks"].append(
            {"id": "c4", "type": "unknown_unverified_type", "required": True, "resolve_at": "validation",
             "description": "Never verified", "expected_evidence": "none"}
        )
        (attempt / "open-checks.json").unlink()
        write_json(attempt / "source-study.json", plan)
        initialize_checks(attempt)
        resolve_delivery_checks(attempt, run, report, parity)
        try:
            require_closed_checks(attempt, hashes)
        except ValueError as err:
            assert "c4" in str(err)
        else:
            raise AssertionError("Unverified required check should remain open and block acceptance")


def test_selector_forwarding_lambda_and_sibling_constant():
    from research_agent.selector_adapter import binding, registry_binding

    sources = {
        "datasets/__init__.py": "from .levir_cd import LEVIRCDDataset",
        "datasets/levir_cd.py": "class LEVIRCDDataset:\n    pass\n",
        "pruning/rtpg_pruner.py": "COEF_LEVIR = {'f1': 0.5, 'f4': 0.5}\nclass FDCPrunePruner:\n    pass\n",
        "pruning/__init__.py": (
            "from .rtpg_pruner import FDCPrunePruner, COEF_LEVIR\n"
            "PRUNER_REGISTRY = {\n"
            "    'fdc-p-levir-paper-1.8': {'factory': lambda *a, **kw: FDCPrunePruner(*a, **kw, coef=COEF_LEVIR)},\n"
            "}\n"
        ),
    }
    bound = registry_binding({"registry_path": "pruning/__init__.py", "key": "fdc-p-levir-paper-1.8"}, sources)
    assert bound is not None
    assert bound["class_name"] == "FDCPrunePruner"
    assert bound["class_path"] == "pruning/rtpg_pruner.py"
    assert bound["kwargs"] == {"coef": {"f1": 0.5, "f4": 0.5}}

    # Chinese mechanism without English word 'select' must still bind exact LEVIR preset without LLM fallback
    chinese_plan = {
        "paper": {},
        "repo": "demo/fdc",
        "commit": "a" * 40,
        "mechanism": "面向遥感变化检测的两阶段训练数据剪枝与核心集选择方法。",
        "adapter": "通过 PRUNER_REGISTRY 使用 fdc-p-levir-paper-1.8 接入训练池。",
    }
    bound_cn = binding(chinese_plan, dict(sources))
    assert bound_cn is not None and bound_cn["key"] == "fdc-p-levir-paper-1.8"


if __name__ == "__main__":
    test_fetch_source_github_token_and_rate_limit_backoff()
    test_drive_direct_url_and_hf_endpoint()
    test_load_checkpoint_pytorch20_and_pytorch24_compat()
    test_official_runner_loads_via_spec_from_file_location()
    test_experience_distills_only_verified_repairs_and_maintains_unified_skill()
    test_run_auto_chains_search_screen_and_live_ui_integrate()
    test_resume_command_uses_live_ui_by_default_and_supports_json()
    test_author_repository_discovers_from_project_page_and_arxiv_comments()
    test_resolve_delivery_checks_closes_verified_runtime_checks_and_blocks_unverified()
    test_selector_forwarding_lambda_and_sibling_constant()
    print("PASS: all 10 server compatibility, experience layer, auto CLI, resume UI, repo discovery, open_checks, and selector factory checks passed")
