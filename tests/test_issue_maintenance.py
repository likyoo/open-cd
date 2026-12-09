import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"issue_agent"))
from maintenance import connect, sync


def test_incremental_checkpoint_and_versions(tmp_path):
    db = connect(tmp_path, "owner/project")
    url = "https://api.github.com/repos/owner/project/issues/3"
    issue = dict(number=3,url=url,html_url=url,user={"login":"user"},title="one",body="b",state="open",comments=0)
    def listing(path):
        return [] if "/comments" in path else [issue]
    sync(db,"owner/project",listing)
    sync(db,"owner/project",listing)
    assert db.execute("select count(*) from jobs").fetchone()[0] == 1
    cursor = db.execute("select value from meta where key='since'").fetchone()[0]
    def broken(path):
        if "/comments" in path:
            raise OSError("offline")
        return [issue | {"title":"changed"}]
    with pytest.raises(OSError):
        sync(db,"owner/project",broken)
    assert db.execute("select value from meta where key='since'").fetchone()[0] == cursor
    assert db.execute("select count(*) from jobs").fetchone()[0] == 1
    issue["title"] = "new"
    sync(db,"owner/project",listing)
    db.close()
    db = connect(tmp_path,"owner/project")
    assert [(json.loads(row["input"])["title"],row["state"]) for row in db.execute("select * from jobs order by id")] == [("one","superseded"),("new","pending")]


def test_resume_finished_attempt_without_second_worker(tmp_path):
    from maintenance import drain, put
    db = connect(tmp_path,"owner/project")
    path = tmp_path/"attempts"/"existing"/"workflow-1"
    path.mkdir(parents=True)
    (path/"workflow.result.json").write_text('{"outcome":"awaiting_review"}')
    with db:
        job=put(db,1,{"title":"test"})
        db.execute("update jobs set state='running',artifact=? where id=?",(str(path.parent),job))
    drain(db,tmp_path,"owner/project")
    assert db.execute("select state from jobs").fetchone()[0] == "awaiting_review"
