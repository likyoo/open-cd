"""Small arXiv Atom client: paginated metadata, explicit limits, bounded retries."""

import re
import time
import hashlib
from dataclasses import dataclass
from datetime import date, datetime, time as day_time, timedelta, timezone
from urllib.parse import urlencode, urlsplit
from pathlib import Path
from xml.etree import ElementTree as ET

import requests

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
DEFAULT_QUERY = '(all:"change detection" OR all:"change-detection") AND (all:"remote sensing" OR all:satellite OR all:aerial OR all:bitemporal OR all:"bi-temporal")'
SHANGHAI = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class Paper:
    paper_id: str
    version: int
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published: str
    updated: str
    url: str
    pdf_url: str


def normalize_id(value: str) -> tuple[str, int]:
    value = value.strip()
    if value.startswith(("http://", "https://")):
        parts = urlsplit(value)
        if parts.hostname not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
            raise ValueError("not an arXiv identifier URL")
        value = re.sub(r"^/(?:abs|pdf)/", "", parts.path)
    value = re.sub(r"^arxiv:\s*", "", value, flags=re.I)
    value = re.sub(r"\.pdf$", "", value)
    match = re.fullmatch(r"(\d{4}\.\d{4,5}|[a-zA-Z][a-zA-Z.\-]*/\d{7})(?:v([1-9]\d*))?", value)
    if not match:
        raise ValueError(f"invalid arXiv identifier: {value}")
    return match[1].lower(), int(match[2] or 1)


def parse_feed(raw: bytes) -> tuple[list[Paper], int, int]:
    root = ET.fromstring(raw)
    if root.tag != f"{{{NS['a']}}}feed":
        raise ValueError("arXiv did not return an Atom feed")
    papers = []
    for entry in root.findall("a:entry", NS):
        def text(name: str) -> str:
            return " ".join((entry.findtext(f"a:{name}", default="", namespaces=NS)).split())
        identifier = text("id")
        if "/api/errors" in identifier:
            raise ValueError(f"arXiv API error: {text('summary')}")
        paper_id, version = normalize_id(identifier)
        if not all(text(key) for key in ("title", "summary", "published", "updated")):
            raise ValueError(f"incomplete paper metadata: {paper_id}")
        for key in ("published", "updated"):
            datetime.fromisoformat(text(key).replace("Z", "+00:00"))
        papers.append(Paper(paper_id, version, text("title"), text("summary"),
                            [" ".join((author.findtext("a:name", default="", namespaces=NS)).split())
                             for author in entry.findall("a:author", NS)],
                            [category.attrib["term"] for category in entry.findall("a:category", NS)],
                            text("published"), text("updated"), f"https://arxiv.org/abs/{paper_id}v{version}",
                            f"https://arxiv.org/pdf/{paper_id}v{version}"))
    total = root.findtext("o:totalResults", namespaces=NS)
    start = root.findtext("o:startIndex", namespaces=NS)
    if total is None or start is None or int(total) < 0 or int(start) < 0:
        raise ValueError("missing or invalid arXiv pagination metadata")
    return papers, int(total), int(start)


def build_query(query: str, since: date, until: date) -> str:
    if since > until or not query.strip():
        raise ValueError("query must be nonempty and since must not exceed until")
    start = datetime.combine(since, day_time.min, SHANGHAI).astimezone(timezone.utc)
    end = datetime.combine(until, day_time(23, 59), SHANGHAI).astimezone(timezone.utc)
    return f"({query}) AND submittedDate:[{start:%Y%m%d%H%M} TO {end:%Y%m%d%H%M}]"


class ArxivClient:
    def __init__(self, *, timeout: float = 30, retries: int = 2, cache_dir: Path | None = None):
        if not 0 < timeout <= 120 or not 0 <= retries <= 3:
            raise ValueError("timeout must be 0..120 seconds; retries 0..3")
        self.timeout, self.retries = timeout, retries
        self.last_request = 0.0
        self.cache_dir, self.cache_hit = cache_dir, False

    @staticmethod
    def query_url(query: str, start: int, count: int) -> str:
        return API + "?" + urlencode({"search_query": query, "start": start, "max_results": count,
                                     "sortBy": "submittedDate", "sortOrder": "descending"})

    def fetch(self, query: str, start: int, count: int) -> tuple[bytes, str]:
        url = self.query_url(query, start, count)
        self.cache_hit = False
        cached = self.cache_dir / (hashlib.sha256(url.encode()).hexdigest() + ".atom.xml") if self.cache_dir else None
        if cached and cached.is_file() and 0 <= time.time() - cached.stat().st_mtime < 86400:
            raw = cached.read_bytes()
            parse_feed(raw)
            self.cache_hit = True
            return raw, url
        for attempt in range(self.retries + 1):
            marker = self.cache_dir / ".last_request" if self.cache_dir else None
            previous = float(marker.read_text(encoding="ascii")) if marker and marker.is_file() else 0
            time.sleep(max(0, 3.1 - (time.monotonic() - self.last_request), 3.1 - (time.time() - previous)))
            self.last_request = time.monotonic()
            if marker:
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(str(time.time()), encoding="ascii")
            try:
                with requests.get(url, headers={"User-Agent": "OpenCDResearchAgent/0.1 (metadata discovery)",
                                               "Accept": "application/atom+xml"}, timeout=self.timeout) as response:
                    response.raise_for_status()
                    raw = response.content
                parse_feed(raw)
                if cached:
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    temporary = cached.with_suffix(".tmp")
                    temporary.write_bytes(raw)
                    temporary.replace(cached)
                return raw, url
            except (requests.RequestException, TimeoutError) as error:
                if isinstance(error, requests.HTTPError) and error.response.status_code not in {429, 500, 502, 503, 504}:
                    raise
                if attempt == self.retries:
                    raise
                delay = min(30, 3.1 * 2 ** attempt)
                if isinstance(error, requests.HTTPError):
                    retry_after = error.response.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        if int(retry_after) > 30:
                            raise
                        delay = max(delay, int(retry_after))
                time.sleep(delay)
        raise RuntimeError("unreachable retry state")
