import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "issue_agent"))
from repair import candidate_patch, RepairPolicy
from validation import classify_check


@pytest.mark.parametrize(("text","rc","expected"), [
    ("NameError: name torch is not defined\nREPRODUCED_REPO_BUG",1,"check_invalid"),
    ("Module onnx is not installed!\nREPRODUCED_REPO_BUG",1,"environment_blocked"),
    ("onnx: None\nALL CHECKS PASSED",0,"environment_blocked"),
    ("REPRODUCED_REPO_BUG: numerical assertion failed",1,"reproduced"),
    ("all assertions passed",0,"passed"),
    ("unexpected failure",2,"unverified"),
])
def test_false_reproduction_markers(text,rc,expected):
    assert classify_check(dict(output=text, returncode=rc)) == expected


def test_candidate_patch_roundtrip_with_new_file(tmp_path):
    repo=tmp_path/"repo"
    repo.mkdir()
    subprocess.run(["git","init",str(repo)],check=True,capture_output=True)
    (repo/"code.py").write_text("old\n")
    subprocess.run(["git","-C",str(repo),"add","."],check=True)
    subprocess.run(["git","-C",str(repo),"-c","user.name=Test","-c","user.email=test@example.com",
                    "commit","-qm","baseline"],check=True)
    delivery=tmp_path/"delivery"
    subprocess.run(["git","clone",str(repo),str(delivery)],check=True,capture_output=True)
    (repo/"code.py").write_text("new\n")
    (repo/"added.py").write_text("new module\n")
    patch,digest=candidate_patch(repo,tmp_path)
    assert patch and digest and "added.py" in patch.read_text()
    subprocess.run(["git","-C",str(delivery),"apply",str(patch)],check=True)
    assert (delivery/"code.py").read_text()=="new\n"
    assert (delivery/"added.py").read_text()=="new module\n"
    assert subprocess.check_output(["git","-C",str(repo),"diff","--cached"]) == b""


def test_policy_rejects_unbounded_limits():
    with pytest.raises(ValueError):
        RepairPolicy(budget_seconds=0)
