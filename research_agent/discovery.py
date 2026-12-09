"""One bounded discovery run; evidence and candidates are saved before human review."""

import json
import re
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4

from .arxiv import ArxivClient, build_query, parse_feed
from .store import PaperStore


def write_json(path: Path, value: dict | list) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def screen(paper: dict) -> dict:
    text = re.sub(r"[-\s]+", " ", paper["title"] + " " + paper["abstract"]).lower()
    change_detection = bool(re.search(r"\bchange detection\b", text))
    domain = [term for term in ("remote sensing", "satellite", "aerial", "bitemporal", "bi temporal", "multitemporal", "multi temporal", "earth observation") if term in text]
    return {"rule_version": "opencd-metadata-1", "relevant": change_detection and bool(domain),
            "reason": "change detection and remote-sensing context" if change_detection and domain else "missing change-detection or remote-sensing evidence",
            "matched_domain_terms": domain, "decision": "needs_llm_screening" if change_detection and domain else "filtered_by_rules"}


def discover(output: Path, database: Path, query: str, since: date, until: date, **options) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".discovery.lock"
    with lock_path.open("x", encoding="utf-8") as lock:
        try:
            lock.write(datetime.now(timezone.utc).isoformat())
            lock.flush()
            return _discover(output, database, query, since, until, **options)
        finally:
            lock.close()
            lock_path.unlink()


def _discover(output: Path, database: Path, query: str, since: date, until: date, *, limit: int = 50,
             page_size: int = 25, timeout: float = 30, retries: int = 2) -> dict:
    if not 1 <= limit <= 1000 or not 1 <= page_size <= 100:
        raise ValueError("limit must be 1..1000 and page_size 1..100")
    search_query = build_query(query, since, until)
    client = ArxivClient(timeout=timeout, retries=retries, cache_dir=output / "cache")
    output, database = output.resolve(), database.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    run_dir = output / run_id
    run_dir.mkdir()
    store = PaperStore(database)
    report = {"schema_version": "1.0", "run_id": run_id, "status": "running", "source": "arxiv",
              "started_at": datetime.now(timezone.utc).isoformat(), "query": search_query,
              "window": {"since": since.isoformat(), "until": until.isoformat(), "timezone": "Asia/Shanghai", "field": "submittedDate"},
              "limit": limit, "page_size": page_size, "database": str(database), "run_dir": str(run_dir),
              "requests": [], "papers": [], "candidate_ids": []}
    try:
        store.save_run(report)
        write_json(run_dir / "result.json", report)
        papers, offset, total = [], 0, None
        while len(papers) < limit and (total is None or offset < total):
            count = min(page_size, limit - len(papers), total - offset if total is not None else page_size)
            request_info = {"url": client.query_url(search_query, offset, count), "status": "requesting"}
            report["requests"].append(request_info)
            raw, url = client.fetch(search_query, offset, count)
            raw_path = run_dir / f"page-{offset:05}.atom.xml"
            raw_path.write_bytes(raw)
            request_info.update({"url": url, "status": "received", "raw_feed": str(raw_path), "cache_hit": client.cache_hit,
                                 "fetched_at": datetime.now(timezone.utc).isoformat()})
            batch, total, returned_start = parse_feed(raw)
            if returned_start != offset or (not batch and offset < total):
                raise ValueError("unexpected arXiv pagination; refusing to report complete discovery")
            if len(batch) > count:
                raise ValueError("arXiv returned more entries than requested")
            papers.extend(batch)
            offset += len(batch)
        # Deduplicate within this response as well as across runs, keeping the highest version.
        unique = {}
        for paper in papers:
            previous = unique.get(paper.paper_id)
            if previous is None or (paper.version, paper.updated) > (previous.version, previous.updated):
                unique[paper.paper_id] = paper
        observations = store.record_papers(list(unique.values()), datetime.now(timezone.utc).isoformat())
        for observation in observations:
            observation["screening"] = screen(observation["paper"])
        candidates = [item for item in observations if item["screening"]["relevant"]]
        report |= {"status": "completed", "total_results": total, "fetched_entries": len(papers),
                   "unique_papers": len(observations), "truncated": len(papers) < (total or 0),
                   "counts": dict(Counter(item["disposition"] for item in observations)),
                   "papers": observations, "candidate_ids": [item["paper"]["paper_id"] for item in candidates],
                   "candidate_count": len(candidates), "finished_at": datetime.now(timezone.utc).isoformat(),
                   "integration_status": "not_started", "task_creation": "not_started_pending_llm_screening"}
        store.save_run(report)
        write_json(run_dir / "candidates.json", candidates)
        write_json(run_dir / "result.json", report)
        return report
    except Exception as error:
        report |= {"status": "failed", "error": {"type": type(error).__name__, "message": str(error)},
                   "finished_at": datetime.now(timezone.utc).isoformat()}
        store.save_run(report)
        write_json(run_dir / "result.json", report)
        raise
    finally:
        store.close()
