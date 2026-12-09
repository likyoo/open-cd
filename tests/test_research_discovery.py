import json
import sqlite3
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from contextlib import closing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent.arxiv import ArxivClient, build_query, normalize_id, parse_feed
from research_agent.discovery import discover, screen
from research_agent.store import PaperStore

FEED = b'''<feed xmlns="http://www.w3.org/2005/Atom" xmlns:o="http://a9.com/-/spec/opensearch/1.1/">
<o:totalResults>1</o:totalResults><o:startIndex>0</o:startIndex><entry>
<id>http://arxiv.org/abs/2401.01234v2</id><title>Remote Sensing Change Detection</title>
<summary>A bi-temporal satellite image method.</summary><published>2024-01-03T00:00:00Z</published><updated>2024-02-03T00:00:00Z</updated>
<author><name>A. Author</name></author><category term="cs.CV"/></entry></feed>'''


def test_atom_parsing_ids_and_screening():
    papers, total, start = parse_feed(FEED)
    assert total == 1 and start == 0 and papers[0].version == 2
    assert papers[0].authors == ["A. Author"] and papers[0].categories == ["cs.CV"]
    assert normalize_id("https://arxiv.org/pdf/2401.01234v3.pdf") == ("2401.01234", 3)
    assert normalize_id("hep-th/9901001v2") == ("hep-th/9901001", 2)
    assert screen({"title": papers[0].title, "abstract": papers[0].abstract})["decision"] == "needs_llm_screening"
    assert not screen({"title": "Change detection", "abstract": "neural activity in the brain"})["relevant"]
    assert not screen({"title": "Satellite classification", "abstract": "single image segmentation"})["relevant"]


def test_malformed_feed_and_error_entry_are_not_empty_success():
    error_feed = b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/api/errors#x</id><summary>bad query</summary></entry></feed>'
    for raw in [b"<html>upstream unavailable</html>", error_feed, FEED.replace(b"<o:startIndex>0</o:startIndex>", b""), FEED.replace(b"2024-01-03T00:00:00Z", b"not-a-date")]:
        try:
            parse_feed(raw)
        except ValueError:
            pass
        else:
            raise AssertionError("bad feed accepted")
    for identifier in ["https://example.org/abs/2401.01234", "not-a-paper", "2401.01234v0"]:
        try:
            normalize_id(identifier)
        except ValueError:
            pass
        else:
            raise AssertionError("bad ID accepted")


def test_window_converts_shanghai_dates_to_utc():
    query = build_query('all:"change detection"', date(2024, 1, 1), date(2024, 1, 7))
    assert "submittedDate:[202312311600 TO 202401071559]" in query
    try:
        build_query("x", date(2024, 2, 1), date(2024, 1, 1))
    except ValueError:
        pass
    else:
        raise AssertionError("reversed dates accepted")


def test_persistent_dedup_versions_and_run_history(tmp_path):
    paper = parse_feed(FEED)[0][0]
    path = tmp_path / "papers.sqlite3"
    store = PaperStore(path)
    try:
        assert store.record_papers([paper], "first")[0]["disposition"] == "new"
        assert store.record_papers([paper], "second")[0]["disposition"] == "known"
        newer = replace(paper, version=3, updated="2024-03-03T00:00:00Z")
        assert store.record_papers([newer], "third")[0]["disposition"] == "updated"
        older = store.record_papers([paper], "fourth")[0]
        assert older["disposition"] == "older_version" and older["paper"]["version"] == 3
        store.save_run({"run_id": "run1", "status": "running"})
        store.save_run({"run_id": "run1", "status": "failed", "error": "test"})
    finally:
        store.close()
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1
        assert connection.execute("SELECT first_seen, last_seen FROM papers").fetchone() == ("first", "fourth")
        assert connection.execute("SELECT status FROM search_runs WHERE run_id='run1'").fetchone()[0] == "failed"


def test_unknown_database_version_is_rejected(tmp_path):
    path = tmp_path / "future.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA user_version=99")
    try:
        PaperStore(path)
    except ValueError:
        pass
    else:
        raise AssertionError("future schema overwritten")


def seed_cache(output, query, start, count, feed):
    import hashlib

    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    url = ArxivClient.query_url(query, start, count)
    (cache / (hashlib.sha256(url.encode()).hexdigest() + ".atom.xml")).write_bytes(feed)


def test_full_discovery_from_cached_atom_and_repeat_dedup(tmp_path):
    first, last = date(2024, 1, 1), date(2024, 12, 31)
    query = build_query("all:test", first, last)
    seed_cache(tmp_path, query, 0, 5, FEED)
    database = tmp_path / "papers.sqlite3"
    one = discover(tmp_path, database, "all:test", first, last, limit=5, page_size=5)
    two = discover(tmp_path, database, "all:test", first, last, limit=5, page_size=5)
    assert one["status"] == "completed" and one["counts"] == {"new": 1} and not one["truncated"]
    assert two["counts"] == {"known": 1} and two["candidate_count"] == 1 and two["requests"][0]["cache_hit"]
    assert not (tmp_path / ".discovery.lock").exists()
    assert json.loads((Path(two["run_dir"]) / "candidates.json").read_text(encoding="utf-8"))[0]["paper"]["version"] == 2
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM search_runs").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1


def test_paging_and_truncation_are_explicit(tmp_path):
    first = last = date(2024, 1, 1)
    query = build_query("all:test", first, last)
    page1 = FEED.replace(b"<o:totalResults>1", b"<o:totalResults>3")
    page2 = page1.replace(b"<o:startIndex>0", b"<o:startIndex>1").replace(b"2401.01234", b"2401.01235")
    seed_cache(tmp_path, query, 0, 1, page1)
    seed_cache(tmp_path, query, 1, 1, page2)
    report = discover(tmp_path, tmp_path / "papers.sqlite3", "all:test", first, last, limit=2, page_size=1)
    assert report["fetched_entries"] == 2 and report["total_results"] == 3 and report["truncated"]
    assert len(report["requests"]) == 2 and report["unique_papers"] == 2


def test_failure_is_persisted_and_lock_released(tmp_path):
    first = last = date(2024, 1, 1)
    query = build_query("all:test", first, last)
    seed_cache(tmp_path, query, 0, 1, FEED.replace(b"<o:startIndex>0", b"<o:startIndex>4"))
    database = tmp_path / "papers.sqlite3"
    try:
        discover(tmp_path, database, "all:test", first, last, limit=1, page_size=1)
    except ValueError:
        report = json.loads(next(tmp_path.glob("*/result.json")).read_text(encoding="utf-8"))
        assert report["status"] == "failed" and report["error"]["type"] == "ValueError"
        assert not (tmp_path / ".discovery.lock").exists()
        with closing(sqlite3.connect(database)) as connection:
            assert connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 0
            assert connection.execute("SELECT status FROM search_runs").fetchone()[0] == "failed"
    else:
        raise AssertionError("bad paging reported success")


def test_empty_result_is_success_and_concurrent_run_is_rejected(tmp_path):
    first = last = date(2024, 1, 1)
    query = build_query("all:test", first, last)
    empty = b'<feed xmlns="http://www.w3.org/2005/Atom" xmlns:o="http://a9.com/-/spec/opensearch/1.1/"><o:totalResults>0</o:totalResults><o:startIndex>0</o:startIndex></feed>'
    seed_cache(tmp_path, query, 0, 1, empty)
    report = discover(tmp_path, tmp_path / "papers.sqlite3", "all:test", first, last, limit=1, page_size=1)
    assert report["status"] == "completed" and report["candidate_count"] == 0 and not report["truncated"]
    (tmp_path / ".discovery.lock").write_text("another run", encoding="utf-8")
    try:
        discover(tmp_path, tmp_path / "papers.sqlite3", "all:test", first, last, limit=1, page_size=1)
    except FileExistsError:
        assert (tmp_path / ".discovery.lock").read_text(encoding="utf-8") == "another run"
    else:
        raise AssertionError("concurrent run permitted")
