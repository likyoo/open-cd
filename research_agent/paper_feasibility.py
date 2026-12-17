"""Collect author-source evidence and judge a selected paper against the target checkout."""

import json
import os
import re
import io
import shutil
import subprocess
from pathlib import Path, PurePosixPath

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


def pdf_repository_links(content: bytes) -> set[str]:
    if len(content) > 25 * 1024 * 1024 or not content.startswith(b'%PDF-'):
        raise ValueError('Invalid or oversized paper PDF')
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            import pymupdf
        except ImportError:
            pymupdf = None
        if pymupdf is not None:
            with pymupdf.open(stream=content, filetype='pdf') as document:
                texts = [page.get_text() + '\n' + '\n'.join(str(link.get('uri', '')) for link in page.get_links()) for page in document]
                return _extract_github_repos('\n'.join(texts))
        executable = shutil.which('pdftotext')
        if not executable:
            raise RuntimeError('PDF discovery requires pypdf or pdftotext')
        reply = subprocess.run([executable, '-', '-'], input=content, capture_output=True, timeout=40, check=True)
        return _extract_github_repos(reply.stdout.decode('utf-8', errors='replace'))
    reader = PdfReader(io.BytesIO(content))
    text = []
    for page in reader.pages[:100]:
        text.append(page.extract_text() or '')
        for annotation in page.get('/Annots', []):
            action = annotation.get_object().get('/A', {})
            text.append(str(action.get('/URI', '')))
    return _extract_github_repos('\n'.join(text))


def discovery_status(links: set[str], attempts: list[dict]) -> str:
    if links:
        return 'found' if len(links) == 1 else 'ambiguous'
    if any(row['status'] == 'network_error' for row in attempts):
        return 'network_error'
    if any(row['status'] == 'extraction_error' for row in attempts):
        return 'extraction_error'
    return 'not_found'


def discover_repositories(paper: dict) -> dict:
    attempts = []
    def read(url, pdf=False):
        try:
            response = fetch_source(url, timeout=30, stream=pdf)
            if pdf:
                try:
                    data = bytearray()
                    for block in response.iter_content(chunk_size=65536):
                        data.extend(block)
                        if len(data) > 25 * 1024 * 1024:
                            raise ValueError('Paper PDF exceeds discovery size limit')
                    links = pdf_repository_links(bytes(data))
                    text = ''
                finally:
                    response.close()
            else:
                text = response.text
                links = _extract_github_repos(text)
            attempts.append({'url': url, 'status': 'read', 'links': sorted(links)})
            return links, text
        except requests.RequestException as error:
            attempts.append({'url': url, 'status': 'network_error', 'error_type': type(error).__name__})
        except (ValueError, RuntimeError, subprocess.SubprocessError) as error:
            attempts.append({'url': url, 'status': 'extraction_error', 'error_type': type(error).__name__})
        return set(), ''

    text = f"{paper.get('abstract', '')}\n{paper.get('comment', '')}"
    links = _extract_github_repos(text)
    provenance = paper.get('url', '')
    if not links:
        for page in list(dict.fromkeys(PROJECT_PAGE.findall(text)))[:3]:
            cleaned = page.rstrip('.,;)]}')
            links, _ = read(cleaned)
            if links:
                provenance = cleaned
                break
    abs_url = paper.get('url', '')
    if not links and abs_url.startswith('https://arxiv.org/abs/'):
        _, html = read(abs_url)
        combined = '\n'.join(re.findall(r'<td class="tablecell comments[^"]*">(.*?)</td>', html, re.S | re.I))
        links = _extract_github_repos(combined)
        provenance = abs_url
        if not links:
            for page in list(dict.fromkeys(PROJECT_PAGE.findall(combined)))[:2]:
                cleaned = page.rstrip('.,;)]}')
                links, _ = read(cleaned)
                if links:
                    provenance = cleaned
                    break
    if not links:
        pdf_url = paper.get('pdf_url') or abs_url.replace('/abs/', '/pdf/')
        if re.fullmatch(r'https://arxiv\.org/pdf/[A-Za-z0-9./-]+', pdf_url):
            links, _ = read(pdf_url, pdf=True)
            provenance = pdf_url
    if not links:
        queries = [str(paper.get('paper_id', '')) + ' in:readme', '"' + paper.get('title', '') + '" in:readme']
        title = paper.get('title', '')
        method = title.split(':', 1)[0].strip() if ':' in title else ''
        if os.environ.get("OPENCD_DISCOVERY_SECONDARY","1") != "0" and method and len(method.split()) <= 5:
            queries.append('"'+method+'" change detection in:name,description,readme')
        authors = paper.get('authors', [])
        if os.environ.get("OPENCD_DISCOVERY_SECONDARY","1") != "0" and authors and title:
            queries.append('"'+title.split(':', 1)[0][:80]+'" '+str(authors[0]).split()[-1]+' in:readme')
        for query in queries:
            if not query.strip() or query == ' in:readme':
                continue
            url = 'https://api.github.com/search/repositories'
            try:
                result = fetch_source(url, params={'q': query, 'per_page': 3}, timeout=20).json()
                candidates = set()
                for item in result.get('items', []):
                    candidates |= _extract_github_repos(item.get('html_url', ''))
                attempts.append({'url': url, 'query': query, 'status': 'read', 'links': sorted(candidates)})
                if candidates:
                    links = candidates
                    provenance = url
                    break
            except requests.RequestException as error:
                attempts.append({'url': url, 'status': 'network_error', 'error_type': type(error).__name__})
    return {'links': sorted(links), 'provenance': provenance, 'attempts': attempts,
            'discovery_status': discovery_status(links, attempts)}


def _discover_github_from_secondary_sources(paper: dict) -> tuple[set[str], str | None]:
    result = discover_repositories(paper)
    return set(result['links']), result['provenance']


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
    discovery = discover_repositories(paper)
    links = set(discovery['links'])
    provenance = discovery['provenance']
    if len(links) != 1:
        return {'status': 'needs_evidence', 'reason': 'Author repository discovery: ' + discovery['discovery_status'],
                **discovery}
    try:
        audit = inspect_repository(next(iter(links)))
        # External project pages or PDF bodies may cite unrelated repositories; verify paper identity there.
        # Links taken directly from the paper's own arXiv /abs/ record (abstract or author Comments) are already author-declared.
        if provenance != paper['url']:
            readme_candidates = [
                f for f in audit.get("files", [])
                if PurePosixPath(f).parent == PurePosixPath(".") and PurePosixPath(f).name.lower().startswith("readme")
            ] or ["README.md"]
            normalize = lambda value: re.sub(r'[^a-z0-9]', '', value.lower())
            paper_id = str(paper.get('paper_id', '')).lower()
            norm_title = normalize(paper['title']) if paper.get('title') else ''
            verified = False
            fetched_any = False
            last_error: requests.RequestException | None = None
            for candidate_name in readme_candidates[:4]:
                try:
                    readme = fetch_source(f"https://raw.githubusercontent.com/{audit['repo']}/{audit['commit']}/{candidate_name}").text
                except requests.RequestException as err:
                    last_error = err
                    continue
                fetched_any = True
                title_match = bool(norm_title) and norm_title in normalize(readme)
                id_match = bool(paper_id) and paper_id in readme.lower()
                if title_match or id_match:
                    verified = True
                    break
            if not verified:
                if not fetched_any and last_error is not None:
                    return {'status': 'needs_evidence', 'reason': 'Repository README inspection network error',
                            **(discovery | {'discovery_status': 'network_error'}), 'error_type': type(last_error).__name__}
                return {'status': 'needs_evidence', 'reason': 'Discovered repository lacks verified paper identity',
                        **(discovery | {'discovery_status': 'ambiguous'})}
    except requests.RequestException as error:
        return {'status': 'needs_evidence', 'reason': 'Repository inspection network error',
                **(discovery | {'discovery_status': 'network_error'}), 'error_type': type(error).__name__}
    return audit | {'provenance': provenance, 'discovery': discovery}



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

