import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"issue_agent"))
from readonly_environment import ReadOnlyEnvironment


def test_windows_search_and_evidence_recovery(tmp_path):
    repo=tmp_path/"repo"
    repo.mkdir()
    subprocess.run(["git","init",str(repo)],check=True,capture_output=True)
    (repo/"large.py").write_text("\n".join("TARGET" if i==250 else f"line{i}" for i in range(500)))
    subprocess.run(["git","-C",str(repo),"add","."],check=True)
    subprocess.run(["git","-C",str(repo),"-c","user.name=Test","-c","user.email=test@example.com","commit","-qm","base"],check=True)
    evidence=tmp_path/"evidence"
    evidence.mkdir()
    (evidence/"output.json").write_text(json.dumps({"extra":{"raw_output":"\n".join(str(i) for i in range(300))}}))
    env=ReadOnlyEnvironment(cwd=str(repo),evidence_root=evidence)
    first=env.execute({"command":"git show HEAD:large.py"})
    assert "Next window:" in first["output"] and "TARGET" not in first["output"]
    window=env.execute({"command":"git show HEAD:large.py | sed -n '241,280p'"})
    assert "251: TARGET" in window["output"]
    search=env.execute({"command":'git grep -n -F -- "TARGET" HEAD -- large.py'})
    assert "251:TARGET" in search["output"]
    insensitive=env.execute({"command":'git grep -n -i -F -- "target" HEAD -- large.py'})
    assert "251:TARGET" in insensitive["output"]
    head=env.execute({"command":"git ls-files | head -5"})
    assert head["returncode"]==0 and "large.py" in head["output"]
    recovered=env.execute({"command":f'cat "{(evidence/"output.json").as_posix()}" | sed -n \'201,220p\''})
    assert "201: 200" in recovered["output"]
    assert env.execute({"command":f'cat "{(repo/"large.py").as_posix()}"'})["returncode"]==1
    assert env.execute({"command":"git show HEAD:large.py; echo unsafe"})["returncode"]==1
