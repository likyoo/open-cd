"""Regression checks for the screened-paper handoff and source-study gate."""

import json
from pathlib import Path

import pytest

from research_agent.relevance import FIELD_LABELS
from research_agent.selected_paper import select
from research_agent.source_study import usable


def test_handoff_finds_existing_version_across_batches(tmp_path: Path):
    paper = {"paper_id":"2401.01234","version":1,"title":"Paired-image change detection",
             "abstract":"A paired-image network estimates building changes."}
    assessment = {**dict.fromkeys(FIELD_LABELS,"Paired-image change detection"),
                  "decision":"review","reference":"levir","evidence":[paper["abstract"]]}
    for batch in ("a","z"):
        folder = tmp_path / batch
        folder.mkdir()
        (folder/"candidates.json").write_text(json.dumps([{"paper":paper}]),encoding="utf-8")
    screened = tmp_path/"a"/"screen"
    screened.mkdir()
    source = tmp_path/"a"/"candidates.json"
    snapshot = screened/"assessments.json"
    snapshot.write_text(json.dumps({"schema_version":2,"source":str(source),"rows":[
        {"paper_id":paper["paper_id"],"version":1,"title":paper["title"],"assessment":assessment}]}),encoding="utf-8")
    handoff = select("2401.01234v1",tmp_path,tmp_path/"cache")
    assert handoff.metadata_source == str(source) and handoff.assessment_source == str(snapshot)
    with pytest.raises(ValueError,match="matching paper version"):
        select("2401.01234v2",tmp_path,tmp_path/"cache",snapshot)


def test_placeholder_or_readme_only_does_not_authorize_implementation():
    plan = dict.fromkeys(("mechanism","adapter","protocol","control"),"x")
    plan["evidence"] = [{"path":"README.md","quote":"git clone example"}]
    assert not usable(plan)
    for name in ("mechanism","adapter","protocol","control"):
        plan[name] = f"{name} has a detailed, independently checkable explanation."
    assert not usable(plan)
    plan["evidence"] = [{"path":"models/change.py","quote":"def forward(self, first, second):"}]
    assert usable(plan)
