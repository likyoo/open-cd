"""Collect file-level leads for manual feasibility review at a fixed GitHub commit."""

import re
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import requests
import typer

from .discovery import write_json


def fetch_source(url: str, *, timeout: int = 30, **kwargs) -> requests.Response:
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=timeout, **kwargs)
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            if isinstance(exc, requests.HTTPError) and exc.response.status_code not in {500, 502, 503, 504}:
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def inspect_repository(repo: str) -> dict:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or any(part in {".", ".."} for part in repo.split("/")):
        raise ValueError("Expected a GitHub owner/repository name")
    api = f"https://api.github.com/repos/{repo}"
    try:
        commit = fetch_source(f"{api}/commits/HEAD", timeout=30)
        sha = commit.json()["sha"]
    except requests.HTTPError as error:
        if error.response.status_code != 429:
            raise
        commits = fetch_source(f"{api}/commits", params={"per_page": 1}, timeout=30).json()
        sha = commits[0]["sha"]
    tree = fetch_source(f"{api}/git/trees/{sha}", params={"recursive": 1}, timeout=30)
    listing = tree.json()
    files = sorted(item["path"] for item in listing["tree"] if item["type"] == "blob"
                   and item["mode"] in {"100644", "100755"} and item.get("size", 0) <= 512_000)
    checks = {
        "model_source": (r"(?:^|/)(?:(?:models?|backbones?|networks?)/.*|model)\.py$", r"^\s*class \w+\("),
        "algorithm_source": (r"(?:^|/)pruning/.*\.py$", r"^\s*class \w+\("),
        "configuration": (r"(?:^|/)(?:configs?|cfgs)/.*\.(?:ya?ml|py)$", r"^\s*[\w.-]+\s*[:=]\s*\S"),
        "dataset_instructions": (r"(?:^|/)(?:readme|data[^/]*)\.md$", r"dataset_root|train\.txt|data_root|LEVIR.{0,30}(path|folder|root)"),
        "entry_point": (r"(?:^|/)(?:train|inference|test|prune|run_experiment)[^/]*\.py$", r"""^\s*if __name__\s*==\s*['"]__main__['"]"""),
    }
    results = {}
    for role, (path_pattern, content_pattern) in checks.items():
        matches = [p for p in files if re.search(path_pattern, p, re.I)]
        # Inspect named implementations before package setup and helpers.
        matches.sort(key=lambda p: (PurePosixPath(p).stem.startswith(("__", "base", "basic")), len(p), p))
        evidence = []
        for path in matches[:10]:
            encoded = quote(path)
            response = fetch_source(f"https://raw.githubusercontent.com/{repo}/{sha}/{encoded}", timeout=30)
            for line, snippet in enumerate(response.content.decode("utf-8-sig", errors="replace").splitlines(), 1):
                if re.search(content_pattern, snippet, re.I):
                    evidence.append({"path": path, "line": line, "text": snippet.strip()[:240],
                                     "url": f"https://github.com/{repo}/blob/{sha}/{encoded}#L{line}"})
                    break
            if len(evidence) == 3:
                break
        results[role] = {"status": "file_evidence" if evidence else "no_evidence_found", "evidence": evidence}
    return {"repo": repo, "commit": sha, "tree_truncated": listing["truncated"], "checks": results,
            "execution": "not_run"}


def audit(repo: str, output: Path = typer.Option(...), paper_id: str = typer.Option(...)) -> None:
    """Read an author repository and save evidence for one paper."""
    report = inspect_repository(repo)
    output.mkdir(parents=True, exist_ok=True)
    if not re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", paper_id):
        raise ValueError("Expected a numeric arXiv ID")
    write_json(output / f"{paper_id}.json", {"paper_id": paper_id, **report})
