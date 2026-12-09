"""SQLite metadata index and run history; not a TaskManager or integration approval store."""

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .arxiv import Paper


class PaperStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=10)
        self.connection.execute("PRAGMA foreign_keys=ON")
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        if version not in {0, 1}:
            self.connection.close()
            raise ValueError(f"unsupported research database version: {version}")
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY, version INTEGER NOT NULL,
                metadata_json TEXT NOT NULL, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS search_runs (
                run_id TEXT PRIMARY KEY, status TEXT NOT NULL, report_json TEXT NOT NULL
            );
            PRAGMA user_version=1;
        ''')

    def close(self) -> None:
        self.connection.close()

    def save_run(self, report: dict) -> None:
        with self.connection:
            self.connection.execute("INSERT INTO search_runs VALUES (?, ?, ?) ON CONFLICT(run_id) DO UPDATE SET status=excluded.status, report_json=excluded.report_json",
                                    (report["run_id"], report["status"], json.dumps(report, ensure_ascii=False)))

    def record_papers(self, papers: list[Paper], timestamp: str) -> list[dict]:
        observations = []
        with self.connection:
            for paper in papers:
                previous = self.connection.execute("SELECT metadata_json FROM papers WHERE paper_id=?", (paper.paper_id,)).fetchone()
                metadata = asdict(paper)
                state = "new"
                if previous:
                    old = json.loads(previous[0])
                    if paper.version < old["version"]:
                        state, metadata = "older_version", old
                    elif paper.version > old["version"] or datetime.fromisoformat(paper.updated.replace("Z", "+00:00")) > datetime.fromisoformat(old["updated"].replace("Z", "+00:00")):
                        state = "updated"
                    else:
                        state, metadata = "known", old
                self.connection.execute("INSERT INTO papers VALUES (?, ?, ?, ?, ?) ON CONFLICT(paper_id) DO UPDATE SET version=excluded.version, metadata_json=excluded.metadata_json, last_seen=excluded.last_seen",
                                        (paper.paper_id, metadata["version"], json.dumps(metadata, ensure_ascii=False), timestamp, timestamp))
                observations.append({"paper": metadata, "disposition": state, "observed_version": paper.version})
        return observations
