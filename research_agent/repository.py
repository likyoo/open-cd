"""Collect file-level leads for manual feasibility review at a fixed GitHub commit."""

import os
import re
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import requests
import typer

from .discovery import write_json


def _rate_limit_wait(response: requests.Response | None, attempt: int) -> float | None:
    if response is None or response.status_code not in {403, 429}:
        return None
    headers = response.headers or {}
    retry_after = headers.get("Retry-After")
    if retry_after and retry_after.isdigit():
        wait = int(retry_after)
        return float(wait) if 0 < wait <= 60 else None
    if headers.get("X-RateLimit-Remaining") == "0":
        reset = headers.get("X-RateLimit-Reset")
        if reset and reset.isdigit():
            wait = int(reset) - int(time.time()) + 1
            return float(max(1, wait)) if wait <= 60 else None
    if response.status_code == 429:
        return float(2 ** attempt)
    return None


def _github_token() -> str:
    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if token:
        return token
    try:
        from platformdirs import user_config_dir

        env_path = Path(os.environ.get("MSWEA_GLOBAL_CONFIG_DIR") or user_config_dir("mini-swe-agent")) / ".env"
        if env_path.is_file():
            for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key.strip() in {"GITHUB_TOKEN", "GH_TOKEN"}:
                    cleaned = value.strip().strip("'\"")
                    if cleaned:
                        return cleaned
    except Exception:
        pass
    return ""


def fetch_source(url: str, *, timeout: int = 30, **kwargs) -> requests.Response:
    for attempt in range(3):
        try:
            request_kwargs = dict(kwargs)
            token = _github_token()
            if url.startswith("https://api.github.com/") and token:
                headers = dict(request_kwargs.get("headers") or {})
                headers.setdefault("Authorization", f"Bearer {token}")
                headers.setdefault("Accept", "application/vnd.github+json")
                request_kwargs["headers"] = headers
            response = requests.get(url, timeout=timeout, **request_kwargs)
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            wait = None
            if isinstance(exc, requests.HTTPError):
                if exc.response is not None and exc.response.status_code in {500, 502, 503, 504}:
                    wait = float(2 ** attempt)
                else:
                    wait = _rate_limit_wait(exc.response, attempt)
                if wait is None:
                    raise
            else:
                wait = float(2 ** attempt)
            if attempt == 2:
                raise
            time.sleep(wait)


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
