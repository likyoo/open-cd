"""Fetch only a bounded dependency closure from the already pinned author revision."""

import json
from pathlib import Path
from urllib.parse import quote

from .author_dependencies import collect_dependencies, package_files, safe_relative
from .repository import fetch_source


def package_entry(entry: str, plan: dict, sources: dict, attempt: Path) -> tuple[dict, dict]:
    if not safe_relative(entry) or not entry.endswith('.py'):
        raise ValueError('Author package entry must be a relative Python source')
    inventory_path = attempt/'author-package-tree.json'
    if inventory_path.is_file():
        tree = json.loads(inventory_path.read_text(encoding='utf-8'))
    else:
        tree = fetch_source(f'https://api.github.com/repos/{plan["repo"]}/git/trees/{plan["commit"]}', params={'recursive':'1'}, timeout=30).json()
        if tree.get('truncated'):
            raise ValueError('Pinned author file tree is incomplete')
        inventory_path.write_text(json.dumps(tree), encoding='utf-8')
    inventory = {row['path'] for row in tree.get('tree',[]) if row.get('type')=='blob'}
    fetched = 0
    def read(path):
        nonlocal fetched
        if fetched >= 24 or not safe_relative(path) or path not in inventory:
            raise ValueError('Author dependency is unavailable or exceeds package-read budget: '+path)
        fetched += 1
        content = fetch_source(f'https://raw.githubusercontent.com/{plan["repo"]}/{plan["commit"]}/{quote(path,safe="/")}', timeout=20).content
        if len(content) > 2*1024**2:
            raise ValueError('Author source/resource exceeds per-file preparation budget')
        sources[path] = content.decode('utf-8-sig')
        return sources[path]
    if entry not in sources:
        read(entry)
    graph = collect_dependencies(entry, sources, inventory, read)
    files, receipts = package_files(graph)
    for receipt in receipts.values():
        receipt['author_commit'] = plan['commit']
    return files, receipts
