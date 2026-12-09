"""Persistent single-repository Issue maintenance. Run with --help for commands."""

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import time
from urllib.parse import urlencode
from uuid import uuid4

from contracts import write_report
from github_client import normalize, pages
from project_settings import load_project_config


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def connect(root, repo):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "maintenance.sqlite3")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY, number INTEGER NOT NULL,
            input TEXT NOT NULL, state TEXT NOT NULL, artifact TEXT);
        CREATE INDEX IF NOT EXISTS issue_versions ON jobs(number,id);
        CREATE TABLE IF NOT EXISTS current(number INTEGER PRIMARY KEY, job INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS sources(path TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS imports(path TEXT PRIMARY KEY, job INTEGER, outcome TEXT, report TEXT);
    """)
    with db:
        db.execute("INSERT OR IGNORE INTO meta VALUES('repo',?)", (repo,))
        if db.execute("SELECT value FROM meta WHERE key='repo'").fetchone()[0] != repo:
            raise ValueError("This data directory belongs to another repository")
    return db


def put(db, number, issue):
    data = json.dumps(issue, ensure_ascii=False, sort_keys=True)
    old = db.execute("SELECT jobs.* FROM current JOIN jobs ON jobs.id=current.job WHERE current.number=?", (number,)).fetchone()
    if old and old["input"] == data:
        return old["id"]
    if old:
        db.execute("UPDATE jobs SET state='superseded' WHERE id=? AND state='pending'", (old["id"],))
    job = db.execute("INSERT INTO jobs(number,input,state) VALUES(?,?,'pending')", (number,data)).lastrowid
    db.execute("INSERT OR REPLACE INTO current VALUES(?,?)", (number,job))
    return job


def import_batch(db, directory, repo):
    snapshot = load(directory / "issue-inputs.json")
    if snapshot["repository"] != repo:
        raise ValueError("Wrong repository in historical snapshot")
    with db:
        db.execute("INSERT OR IGNORE INTO sources VALUES(?)", (str(directory),))
        for key, issue in snapshot["issues"].items():
            number = int(key)
            if not db.execute("SELECT 1 FROM current WHERE number=?", (number,)).fetchone():
                put(db, number, issue)
            path = directory / f"issue-{number}" / "result.json"
            if not path.exists() or db.execute("SELECT 1 FROM imports WHERE path=?", (str(path),)).fetchone():
                continue
            result = load(path)
            reports = list(path.parent.glob("workflow-*/workflow.result.json"))
            report = reports[0] if len(reports)==1 else Path(result["workflow"]) if result.get("workflow") else None
            actual = load(report).get("context", {}).get("issue") if report and report.is_file() else None
            data = json.dumps(actual or issue, ensure_ascii=False, sort_keys=True)
            match = db.execute("SELECT id FROM jobs WHERE number=? AND input=? ORDER BY id DESC LIMIT 1", (number,data)).fetchone()
            job = match[0] if match else db.execute("INSERT INTO jobs(number,input,state) VALUES(?,?,'historical')",(number,data)).lastrowid
            outcome = result.get("outcome") or result["status"]
            db.execute("INSERT INTO imports VALUES(?,?,?,?)", (str(path),job,outcome,str(report) if report else None))
            blocked = "rate limit" in (result.get("error") or {}).get("message","").lower()
            if not blocked:
                db.execute("UPDATE jobs SET state=?,artifact=? WHERE id=? AND state IN ('historical','pending','failed')",
                           (outcome,str(report or path),job))


def sync(db, repo, listing=pages):
    start = datetime.now(timezone.utc).replace(microsecond=0)
    cursor = db.execute("SELECT value FROM meta WHERE key='since'").fetchone()
    params = {"sort":"updated","direction":"asc"}
    if cursor:
        params["since"] = (datetime.fromisoformat(cursor[0])-timedelta(minutes=2)).isoformat()
    changes = {i["url"]:i for i in listing(repo+"/issues?"+urlencode(params | {"state":"all"})) if "pull_request" not in i}
    comments = {}
    for c in listing(repo+"/issues/comments?"+urlencode(params)):
        comments.setdefault(c["issue_url"], []).append(c)
    # Refresh full discussions for changed issues so edits and removed comments are reflected.
    updates = {}
    if cursor:
        from github_client import get_json
        for url in comments.keys()-changes.keys():
            n = int(url.rsplit("/",1)[1])
            if db.execute("SELECT 1 FROM current WHERE number=?", (n,)).fetchone():
                changes[url] = get_json(f"{repo}/issues/{n}")
    for url,i in changes.items():
        rows = comments.get(url,[])
        if cursor or len(rows)!=i["comments"]:
            rows = list(listing(f"{repo}/issues/{i['number']}/comments")) if i["comments"] else []
        by_id = {c["id"]:c for c in rows}
        updates[i["number"]] = normalize(i,[by_id[k] for k in sorted(by_id)])
    with db:
        for n,issue in updates.items():
            put(db,n,issue)
        db.execute("INSERT OR REPLACE INTO meta VALUES('since',?)",(start.isoformat(),))


def drain(db, root, repo):
    from issue_agent import main as worker
    from minisweagent.config import get_config_from_spec
    import yaml
    config = get_config_from_spec("mini.yaml")
    config.setdefault("agent", {})["context_manager"] = {"enabled": True, "evidence_root": str(root / "evidence")}
    config_dir = root / "config"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "mini.yaml").write_text(yaml.safe_dump(config,allow_unicode=True),encoding="utf8")
    os.environ["MSWEA_CONFIG_DIR"] = str(config_dir)
    for row in db.execute("SELECT jobs.* FROM current JOIN jobs ON current.job=jobs.id WHERE state IN ('pending','running') ORDER BY jobs.id").fetchall():
        attempt = Path(row["artifact"]) if row["state"]=="running" else None
        reports = list(attempt.glob("workflow-*/workflow.result.json")) if attempt else []
        final = reports and load(reports[0]).get("outcome") not in (None,"running")
        if not final:
            attempt = root / "attempts" / str(row["id"]) / uuid4().hex[:12]
            attempt.mkdir(parents=True)
            snapshot = attempt / "input.json"
            write_report(snapshot,dict(repository=repo,issues={str(row["number"]):json.loads(row["input"])}))
            with db:
                db.execute("UPDATE jobs SET state='running',artifact=? WHERE id=?",(str(attempt),row["id"]))
            os.environ["MSWEA_ISSUE_RECORDS_ROOT"] = str(attempt)
            prior = db.execute("SELECT artifact FROM jobs WHERE number=? AND id<? AND artifact IS NOT NULL ORDER BY id DESC LIMIT 1",
                               (row["number"],row["id"])).fetchone()
            if prior and Path(prior[0]).is_file():
                previous = load(Path(prior[0]))
                issue = json.loads(row["input"])
                issue["previous_assessment"] = {k: previous.get(k) for k in ("diagnosis","outcome","classification")}
                write_report(snapshot,dict(repository=repo,issues={str(row["number"]):issue}))
            worker(["--issue",str(row["number"]),"--snapshot",str(snapshot)])
            reports = list(attempt.glob("workflow-*/workflow.result.json"))
        report = reports[0] if reports else None
        with db:
            db.execute("UPDATE jobs SET state=?,artifact=? WHERE id=?",(load(report)["outcome"] if report else "failed",str(report or attempt),row["id"]))


def process_alive(pid):
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87
        try:
            code = ctypes.c_ulong()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def recover_inactive_batch(source):
    lock = source / "batch.lock"
    summary = source / "summary.json"
    if not lock.exists() or not summary.exists():
        return False
    state = load(summary)
    if process_alive(state.get("pid")) or process_alive(state.get("worker_pid")):
        return False
    suffix = uuid4().hex[:12]
    write_report(source / f"interrupted-{suffix}.json", state)
    lock.rename(source / f"batch.lock.stale-{suffix}")
    state.update(status="interrupted", interruption_reason="Recorded parent and worker processes have exited")
    write_report(summary, state)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["import","sync","run","status"])
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--batch",type=Path,action="append",default=[])
    parser.add_argument("--wait-active", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    root = args.data.resolve()
    repo = load_project_config().github_repo
    with closing(connect(root,repo)) as db, closing(sqlite3.connect(root/"writer-lock.sqlite3",timeout=1)) as lock:
        if args.command != "status":
            lock.execute("BEGIN IMMEDIATE")
            sources = [Path(r[0]) for r in db.execute("SELECT path FROM sources ORDER BY rowid")]
            for source in dict.fromkeys(sources+[p.resolve() for p in args.batch]):
                if not source.is_dir():
                    print("Historical source unavailable: "+str(source), flush=True)
                    continue
                if args.command == "run":
                    while (source / "batch.lock").exists():
                        if recover_inactive_batch(source):
                            break
                        if not args.wait_active:
                            raise SystemExit("Historical batch still active: "+str(source))
                        print("Waiting for active historical batch: "+str(source), flush=True)
                        time.sleep(30)
                import_batch(db,source,repo)
            if args.command in ("sync","run"):
                sync(db,repo)
            if args.command=="run":
                if args.retry_failed:
                    with db:
                        db.execute("UPDATE jobs SET state='pending' WHERE state='failed' AND id IN (SELECT job FROM current)")
                drain(db,root,repo)
        print(dict(db.execute("SELECT state,count(*) FROM current JOIN jobs ON current.job=jobs.id GROUP BY state").fetchall()))


if __name__ == "__main__":
    main()
