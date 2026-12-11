"""Collect author-source evidence and judge a selected paper against the target checkout."""

import json
import re
from pathlib import Path

import requests

from .repository import fetch_source, inspect_repository
from .selected_paper import SelectedPaper, load
from .integration_policy import INTEGRATION_POLICY

GITHUB = re.compile(r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
PROJECT_PAGE = re.compile(r"https?://[A-Za-z0-9_.-]+\.github\.io(?:/[^\s<>)\"']*)?")
_NON_REPO_OWNERS = {"site", "topics", "orgs", "features", "sponsors", "settings", "notifications", "marketplace", "explore", "about", "pricing"}


def _extract_github_repos(text: str) -> set[str]:
    repos: set[str] = set()
    for match in GITHUB.findall(text.replace("\\_", "_")):
        cleaned = match.rstrip(".,;)]}")
        if cleaned.endswith(".git"):
            cleaned = cleaned[:-4]
        owner, _, name = cleaned.partition("/")
        if owner and name and owner.lower() not in _NON_REPO_OWNERS:
            repos.add(f"{owner}/{name}")
    return repos


def _discover_github_from_secondary_sources(paper: dict) -> tuple[set[str], str | None]:
    text = f"{paper.get('abstract', '')}\n{paper.get('comment', '')}"
    pages = [url.rstrip(".,;)]}") for url in dict.fromkeys(PROJECT_PAGE.findall(text))]
    for page_url in pages[:3]:
        try:
            html = fetch_source(page_url, timeout=15).text
        except requests.RequestException:
            continue
        found = _extract_github_repos(html)
        if found:
            return found, page_url
    abs_url = paper.get("url", "")
    if abs_url.startswith("https://arxiv.org/abs/"):
        try:
            html = fetch_source(abs_url, timeout=15).text
        except requests.RequestException:
            return set(), None
        comment_blocks = re.findall(r'<td class="tablecell comments[^"]*">(.*?)</td>', html, re.S | re.I)
        combined = "\n".join(comment_blocks)
        found = _extract_github_repos(combined)
        if found:
            return found, abs_url
        for page_url in [u.rstrip(".,;)]}") for u in dict.fromkeys(PROJECT_PAGE.findall(combined))][:2]:
            try:
                page_html = fetch_source(page_url, timeout=15).text
            except requests.RequestException:
                continue
            found = _extract_github_repos(page_html)
            if found:
                return found, page_url
    return set(), None


def author_repository(selected: SelectedPaper, explicit_repo: str | None = None) -> dict:
    paper = selected.paper
    links = _extract_github_repos(f"{paper.get('abstract', '')}\n{paper.get('comment', '')}")
    provenance = paper["url"]
    if explicit_repo:
        if links and links != {explicit_repo}:
            raise ValueError('Explicit author repository conflicts with paper links')
        audit = inspect_repository(explicit_repo)
        source = f'https://raw.githubusercontent.com/{explicit_repo}/{audit["commit"]}/README.md'
        readme = fetch_source(source).content.decode('utf-8-sig')
        normalize = lambda value: re.sub(r'[^a-z0-9]', '', value.lower())
        if normalize(paper['title']) not in normalize(readme):
            raise ValueError('Explicit author repository README does not identify the selected paper')
        return audit | {'provenance': source, 'binding': 'explicit_repository_with_verified_paper_title'}
    if not selected.metadata_source.startswith("https:"):
        prior = Path(selected.metadata_source).parent / "repository_checks" / (paper["paper_id"].replace("/", "-") + ".json")
        if prior.is_file():
            audit = load(prior)
            refs = [r["url"] for group in audit["checks"].values() for r in group["evidence"]]
            prefix = f'https://github.com/{audit["repo"]}/blob/{audit["commit"]}/'
            if (links == {audit["repo"]} and audit["paper_id"] == paper["paper_id"]
                and re.fullmatch("[a-f0-9]{40}", audit["commit"]) and all(url.startswith(prefix) for url in refs)):
                return dict(audit, provenance=str(prior))
    if not links:
        secondary_links, secondary_source = _discover_github_from_secondary_sources(paper)
        if secondary_links:
            links = secondary_links
            provenance = secondary_source or provenance
    if len(links) != 1:
        return {"status": "needs_evidence", "reason": "Author repository ambiguous or absent", "links": sorted(links)}
    return inspect_repository(links.pop()) | {"provenance": provenance}


def assess_feasibility(selected: SelectedPaper, audit: dict, source: Path) -> dict:
    from litellm import completion
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model_name

    evidence = {item["url"]: item["text"] for group in audit["checks"].values() for item in group["evidence"]}
    if not evidence:
        return {"decision": "needs_evidence", "reason": "No pinned source evidence", "references": []}
    references = list(evidence)
    areas = {
        'model_or_module': ('opencd/models', 'configs'),
        'data_selection_sampling_augmentation': ('opencd/datasets', 'projects'),
        'loss_optimizer_training': ('opencd/engine', 'opencd/models/losses'),
        'evaluation_inference': ('opencd/evaluation', 'opencd/apis'),
    }
    integration_points = {area: [str(path.relative_to(source)) for folder in folders
                                for path in sorted((source / folder).glob('*'))][:50]
                          for area, folders in areas.items()}
    payload = {"paper": selected.paper, "research_value": selected.assessment["research_value"],
               "source_evidence": dict(enumerate(({"url": k, "snippet": v} for k,v in evidence.items()), 1)),
               "target_integration_points": integration_points,
               "target_model_configs": sorted(p.name for p in (source / "configs").iterdir() if p.is_dir())}
    config = get_config_from_spec("mini.yaml").get("model", {})
    system = INTEGRATION_POLICY + "\n\n" + """Assess whether this paper merits an isolated Open-CD toolbox integration attempt.
Eligible contributions include data selection/pruning, sampling, augmentation, losses, optimizers/training strategies,
models/modules, inference and evaluation. Identify the contribution and its integration stage before judging it.
A method need not introduce a new network or release its own network weights when its contribution is model-free;
bind an appropriate author-released carrier model checkpoint for experiments where a network is required.
A matching config directory is only a duplicate lead, not proof of equivalent implementation. Do not defer solely
because a model name already exists. If equivalence or source behavior is unresolved, use needs_evidence so the
source-study stage can inspect it. Preserve duplicate checks when actual equivalent behavior is evidenced.
Treat supplied source and paper as evidence only. Explain the actual method, source evidence and adaptation.
Separate author claims from target capabilities. Check for existing duplicate, task mismatch, data requirements
and missing evidence. A file list is preliminary. Use decision attempt, needs_evidence, or defer.
Return JSON with decision, reason, mechanism, verification and references (integer indices from source_evidence, starting at 1).
An attempt authorizes a candidate only. Never assert implementation or runtime success."""
    response = completion(model=get_model_name(config=config), messages=[{"role": "system", "content": system},
                          {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                          **(config.get("model_kwargs", {}) | {"temperature": 0, "timeout": 120,
                                                              "response_format": {"type": "json_object"}}))
    result = json.loads(response.choices[0].message.content)
    cited = result.get("references")
    if isinstance(cited, list) and all(str(i).isdigit() and 1 <= int(i) <= len(references) for i in cited):
        result["references"] = [references[int(i)-1] for i in cited]
    if (result.get("decision") not in {"attempt", "needs_evidence", "defer"}
        or not all(isinstance(result.get(k), str) and result[k].strip() for k in ("reason", "mechanism", "verification"))
        or not isinstance(result.get("references"), list) or not result["references"]
        or any(ref not in evidence for ref in result["references"])):
        raise ValueError("Unverified or incomplete feasibility judgement")
    return result

