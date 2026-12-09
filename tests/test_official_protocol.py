"""Offline acceptance-contract checks; no fabricated GPU execution or model outputs."""

import copy
import hashlib
import tempfile
from pathlib import Path

from research_agent.official_assets import MissingEvidence, citations
from research_agent.official_runner import load_author, scores, validate_protocol
from research_agent.paper_official import assess_report


def rejects(call, error=ValueError):
    try:
        call()
    except error:
        return
    raise AssertionError("Invalid evidence was accepted")


def test_report_provenance_coverage_and_recomputed_metrics():
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        path=root/"manifest.json"
        path.write_bytes(b"{}")
        config=root/"candidate.py"
        manifest={"author_commit":"a"*40,"weight":{"sha256":"b"*64},"dataset":{"test_pairs":1},
                  "tolerances":{"metric_absolute":0.0005,"mask_fraction":0.0001}}
        report={"config":str(config),"author_commit":"a"*40,"weight_sha256":"b"*64,
                "manifest_sha256":hashlib.sha256(b"{}").hexdigest(),"test_pixels":100,"test_pairs":1,
                "mask_disagreement_pixels":0,"author":scores([80,2,3,15]),"opencd":scores([80,2,3,15])}
        assert assess_report(report,manifest,path,config)
        for field,value in (("weight_sha256","c"*64),("manifest_sha256","c"*64),("author_commit","c"*40),
                            ("config",str(root/"other.py")),("test_pixels",101),("test_pairs",0),
                            ("test_pairs",2),("mask_disagreement_pixels",101)):
            invalid=copy.deepcopy(report)
            invalid[field]=value
            rejects(lambda:assess_report(invalid,manifest,path,config))
        for value in (float("nan"),float("inf"),0.1):
            invalid=copy.deepcopy(report)
            invalid["author"]["changed_f1"]=value
            rejects(lambda:assess_report(invalid,manifest,path,config))
        invalid=copy.deepcopy(report)
        invalid["mask_disagreement_pixels"]=1
        assert not assess_report(invalid,manifest,path,config)
        path.write_bytes(b"changed")
        rejects(lambda:assess_report(report,manifest,path,config))


def test_protocol_and_citations_require_real_evidence():
    spec={"mean":[0.5]*6,"std":[0.5]*6,"channels":2,"output_kind":"logits","output_index":0,
          "constructor_kwargs":{},"strip_prefix":"module.","state_dict_key":"model","changed_logit_bias":0}
    validate_protocol(spec)
    for field,value in (("std",[0]*6),("mean",[float("nan")]*6),("channels",3),
                        ("output_kind","unknown"),("output_index","0"),("changed_logit_bias",float("inf"))):
        invalid=spec | {field:value}
        rejects(lambda:validate_protocol(invalid))
    text="this is actual author source evidence"
    refs={field:{"path":"author.py","quote":text} for field in ("checkpoint","constructor","normalization","prediction")}
    citations({"evidence":refs},{"author.py":text})
    rejects(lambda:citations({"evidence":refs},{"author.py":"unrelated text"}),MissingEvidence)
    rejects(lambda:citations({"evidence":{}},{}),MissingEvidence)


def test_author_relative_imports_preserve_source_structure():
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        (root/"models").mkdir()
        (root/"models"/"helper.py").write_text("VALUE = 17\n",encoding="utf-8")
        (root/"models"/"network.py").write_text("from .helper import VALUE\nclass Network:\n    value = VALUE\n",encoding="utf-8")
        assert load_author(root,"models/network.py").Network.value == 17
        rejects(lambda:load_author(root,"../outside.py"))


if __name__ == "__main__":
    test_report_provenance_coverage_and_recomputed_metrics()
    test_protocol_and_citations_require_real_evidence()
    test_author_relative_imports_preserve_source_structure()
    print("PASS: official acceptance provenance, coverage, metrics, protocol and citations")
