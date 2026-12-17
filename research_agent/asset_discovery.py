"""Bounded author-repository asset discovery with explicit provenance."""

import json
import os
import re
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, quote, urlparse

import requests

from .repository import fetch_source

WEIGHT_SUFFIXES = ('.pt', '.pth', '.bin', '.ckpt')
LINK = re.compile(r'https://[^\s<>\)\]\"\']+')
ASSET_WORDS = re.compile(r'weight|checkpoint|pre.?train|模型|权重', re.I)


def document_links(documents: dict) -> list[tuple[str, str]]:
    return sorted({(name, match.rstrip('.,;')) for name, text in documents.items()
                   for match in LINK.findall(text)})


def drive_asset(link: str) -> dict | None:
    parsed = urlparse(link)
    if parsed.hostname not in {'drive.google.com', 'drive.usercontent.google.com'}:
        return None
    found = re.fullmatch(r'/file/d/([\w-]+)(?:/view)?/?', parsed.path)
    identity = found.group(1) if found else parse_qs(parsed.query).get('id', [''])[0]
    if not re.fullmatch(r'[\w-]+', identity):
        return None
    return dict(url=f'https://drive.usercontent.google.com/download?id={identity}&export=download&confirm=t',
                source_link=link, name=identity+'.pth', revision=None, drive_file_id=identity)


def discover_assets(repo: str, commit: str, sources: dict, cache: Path, *, max_requests: int = 16) -> tuple[list, dict]:
    from .official_assets import deduplicate_assets, release_zip_assets, tracked_checkpoints, _hf_endpoint

    if type(max_requests) is not int or not 1 <= max_requests <= 32:
        raise ValueError('Asset discovery request budget must be 1..32')
    attempts = []
    remaining = max_requests
    def request(url, **kwargs):
        nonlocal remaining
        if remaining <= 0:
            return None
        remaining -= 1
        try:
            response = fetch_source(url, timeout=20, **kwargs)
            attempts.append(dict(url=url, status='read'))
            return response
        except requests.RequestException as error:
            attempts.append(dict(url=url, status='network_error', error_type=type(error).__name__))
            return None

    api = f'https://api.github.com/repos/{repo}'
    def json_data(reply, kind):
        if reply is None:
            return kind()
        try:
            value = reply.json()
            if not isinstance(value, kind):
                raise ValueError('Unexpected API document type')
            return value
        except ValueError:
            attempts.append(dict(url=reply.url, status='extraction_error'))
            return kind()
    tree_reply = request(f'{api}/git/trees/{commit}', params={'recursive':'1'})
    tree = json_data(tree_reply,dict)
    assets = tracked_checkpoints(repo, commit, tree) if tree_reply is not None and not tree.get('truncated') else []
    if tree.get('truncated'):
        attempts.append(dict(url=api, status='partial_tree; continue_document_release_discovery'))
    if tree_reply is not None:
        for row in tree.get('tree', []):
            name = row.get('path','')
            if row.get('type') != 'blob' or row.get('size',0)>1024 or not name.endswith(WEIGHT_SUFFIXES):
                continue
            reply = request(f'https://raw.githubusercontent.com/{repo}/{commit}/{quote(name,safe="/")}')
            if reply is None:
                continue
            pointer = re.fullmatch(r'version https://git-lfs.github.com/spec/v1\s+oid sha256:([0-9a-f]{64})\s+size (\d+)\s*',reply.text)
            if pointer:
                assets.append(dict(url=f'https://media.githubusercontent.com/media/{repo}/{commit}/{quote(name,safe="/")}',
                    source_link=f'https://github.com/{repo}/blob/{commit}/{quote(name,safe="/")}',revision=commit,name=name,
                    expected_sha256=pointer.group(1),expected_size=int(pointer.group(2)),git_lfs_pointer_sha=row.get('sha')))
        documents = [r['path'] for r in tree.get('tree', []) if r.get('type') == 'blob'
                     and r.get('size', 0) <= 120000 and PurePosixPath(r['path']).suffix.lower() in {'.md','.rst','.txt'}
                     and (PurePosixPath(r['path']).name.lower().startswith('readme') or ASSET_WORDS.search(r['path']))]
        for name in sorted(documents, key=lambda n:(not PurePosixPath(n).name.lower().startswith('readme'), n))[:4]:
            if name in sources:
                continue
            reply = request(f'https://raw.githubusercontent.com/{repo}/{commit}/{quote(name, safe="/")}')
            if reply is not None:
                sources[name] = reply.content.decode('utf-8-sig')[:120000]
    secondary = os.environ.get('OPENCD_ASSET_SECONDARY','1') != '0'
    releases = request(api+'/releases', params={'per_page':5}) if secondary else None
    if releases is not None:
        for release in json_data(releases,list):
            key = '@releases/'+str(release['id'])+'.md'
            urls = [a.get('browser_download_url','') for a in release.get('assets', [])]
            sources[key] = (release.get('html_url','')+'\n'+str(release.get('name') or '')+'\n'+str(release.get('body') or '')+'\n'+'\n'.join(urls))[:80000]
    issues = request(api+'/issues', params={'state':'all','sort':'updated','per_page':10}) if secondary else None
    if issues is not None:
        relevant = [issue for issue in json_data(issues,list) if not issue.get('pull_request') and ASSET_WORDS.search(str(issue.get('title',''))+' '+str(issue.get('body','')))][:3]
        for issue in relevant:
            key = '@issues/'+str(issue['number'])+'.md'
            text = issue.get('html_url','')+'\n'+str(issue.get('title') or '')+'\n'+str(issue.get('body') or '')
            if issue.get('comments'):
                comments = request(f'{api}/issues/{issue["number"]}/comments', params={'per_page':30})
                if comments is not None:
                    for comment in json_data(comments,list):
                        text += '\n'+json.dumps({k:comment.get(k) for k in ('html_url','user','author_association','created_at','body')}, ensure_ascii=False)
            sources[key] = text[:120000]
    archives = 0
    hf_seen = set()
    for origin, link in document_links(sources)[:100]:
        parsed = urlparse(link)
        parts = parsed.path.strip('/').split('/')
        if parsed.username or parsed.password:
            continue
        item = drive_asset(link)
        if item:
            assets.append(item | {'origin_document':origin})
        elif parsed.hostname == 'huggingface.co' and len(parts) >= 2 and parts[0] not in {'spaces','datasets'}:
            model = '/'.join(parts[:2])
            if model in hf_seen:
                continue
            hf_seen.add(model)
            reply = request(f'{_hf_endpoint()}/api/models/{model}', params={'blobs':'true'})
            if reply is None:
                continue
            info = json_data(reply,dict)
            if not info.get('sha'):
                continue
            for entry in info.get('siblings', []):
                name = entry['rfilename']
                if name.endswith(WEIGHT_SUFFIXES):
                    assets.append(dict(url=f'{_hf_endpoint()}/{model}/resolve/{info["sha"]}/{quote(name, safe="/")}',
                                       source_link=link, revision=info['sha'], name=name, hf_model=model,
                                       expected_sha256=entry.get('lfs',{}).get('sha256'), origin_document=origin))
        elif parsed.hostname == 'github.com' and parsed.path.endswith('.zip') and '/releases/download/' in parsed.path:
            if remaining <= 0 or archives >= 1:
                continue
            remaining -= 1
            archives += 1
            try:
                assets.extend(a | {'origin_document':origin} for a in release_zip_assets(link, cache))
            except (requests.RequestException, ValueError) as error:
                attempts.append(dict(url=link, status='asset_error', error_type=type(error).__name__))
        elif parsed.path.lower().endswith(WEIGHT_SUFFIXES):
            assets.append(dict(url=link, source_link=link, name=parts[-1], revision=None, origin_document=origin))
    return deduplicate_assets(assets), dict(attempts=attempts, request_budget=max_requests,
        requests_used=max_requests-remaining, budget_exhausted=remaining == 0,
        status='found' if assets else ('network_error' if any(a['status']=='network_error' for a in attempts) else 'not_found'),
        authority='Candidates require paper/dataset/author identity verification; an issue link alone is not author endorsement')
