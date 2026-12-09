"""获取 GitHub Issue 的标题、正文和链接，不会把 Pull Request 当作 Issue。"""

import json
from urllib.request import Request, urlopen

import os
import time
from urllib.error import HTTPError
from datetime import datetime, timezone
from pathlib import Path
import hashlib


def wait_seconds(error, attempt, now):
    if error.code not in (403, 429):
        return None
    headers = error.headers
    if headers.get("Retry-After", "").isdigit():
        return int(headers["Retry-After"]) + 1
    if headers.get("X-RateLimit-Remaining") == "0" and headers.get("X-RateLimit-Reset", "").isdigit():
        return max(1, int(headers["X-RateLimit-Reset"]) - int(now) + 1)
    if error.code == 429 or "rate limit" in (str(error.reason) + error.read().decode(errors="replace")).lower():
        return 60 * 2**attempt
    return None


def get_json(path):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "open-cd-issue-agent"}
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request("https://api.github.com/repos/" + path, headers=headers)
    for attempt in range(5):
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as error:
            delay = wait_seconds(error, attempt, time.time())
            if delay is None or attempt == 4:
                raise
            print(f"GitHub rate limit: retrying page in {delay}s", flush=True)
            time.sleep(delay)


def pages(path):
    page = 1
    while True:
        separator = "&" if "?" in path else "?"
        rows = get_json(f"{path}{separator}per_page=100&page={page}")
        yield from rows
        if len(rows) < 100:
            return
        page += 1


def normalize(issue, comments):
    if "pull_request" in issue:
        raise ValueError("Expected an Issue, got a pull request")
    return dict(state=issue["state"], author=issue["user"]["login"], title=issue["title"],
                body=issue.get("body") or "", url=issue["html_url"],
                comments=[dict(author=(c.get("user") or {}).get("login") or "deleted",
                               author_association=c["author_association"], body=c.get("body") or "",
                               url=c["html_url"], created_at=c["created_at"]) for c in comments])


def fetch_issue(repo, number):
    path = f"{repo}/issues/{number}"
    issue = get_json(path)
    return normalize(issue, pages(path + "/comments") if issue.get("comments") else [])


def prepare_snapshot(directory, manifest):
    from contracts import write_report
    path = directory / "issue-inputs.json"
    digest = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
    if path.exists():
        if json.loads(path.read_text(encoding="utf8"))["manifest_sha256"] != digest:
            raise ValueError("Manifest changed since snapshot creation")
        return path
    repo = manifest["repository"]
    rows = {i["url"]: i for i in manifest["issues"] if "pull_request" not in i}
    grouped = {url: {} for url in rows}
    for comment in pages(f"{repo}/issues/comments"):
        url = comment["issue_url"]
        if url in grouped:
            grouped[url][comment["id"]] = comment
    inputs = {str(i["number"]): normalize(i, grouped[url].values()) for url,i in rows.items()}
    write_report(path, dict(repository=repo, manifest_sha256=digest,
                            comments_collected_at=datetime.now(timezone.utc).isoformat(), issues=inputs))
    return path


def read_snapshot(path, repo, number):
    snapshot = json.loads(Path(path).read_text(encoding="utf8"))
    if snapshot["repository"] != repo:
        raise ValueError("Wrong snapshot repository")
    return snapshot["issues"][str(number)]
