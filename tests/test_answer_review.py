import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"issue_agent"))
from answer_review import draft_facts,validate_review


def test_fixed_source_and_review_verdict(tmp_path):
    subprocess.run(["git","init",str(tmp_path)],check=True,capture_output=True)
    (tmp_path/"tools").mkdir()
    code="parser.add_argument('-m', '--checkpoint')\nparser.add_argument('-mn', '--model-name')\n"
    (tmp_path/"tools/export.py").write_text(code)
    subprocess.run(["git","-C",str(tmp_path),"add","."],check=True)
    subprocess.run(["git","-C",str(tmp_path),"-c","user.name=Test","-c","user.email=t@example.com","commit","-qm","base"],check=True)
    facts=draft_facts(tmp_path,"HEAD","tools/export.py tools/missing.py")
    assert facts[0]["literal_argument_options"]==[["-m","--checkpoint"],["-mn","--model-name"]]
    assert not facts[1]["exists"]
    result={"verdict":"pass","findings":[],"claims":[{"statement":"different options","status":"supported","evidence":[{"path":"tools/export.py","quote":code.strip()}]}]}
    assert validate_review("ANSWER_REVIEW: "+json.dumps(result),tmp_path,"HEAD")["verdict"]=="pass"
    result["claims"][0]["evidence"][0]["quote"]="invented source text never present"
    with pytest.raises(ValueError):
        validate_review("ANSWER_REVIEW: "+json.dumps(result),tmp_path,"HEAD")
    result["claims"][0].update(status="contradicted",evidence=[])
    with pytest.raises(ValueError):
        validate_review("ANSWER_REVIEW: "+json.dumps(result),tmp_path,"HEAD")
    with pytest.raises(ValueError):
        validate_review("looks good",tmp_path,"HEAD")
