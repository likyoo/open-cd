"""Load the repository-owned task skill independently of optional experience memory."""

import hashlib
from pathlib import Path

from .discovery import write_json


def task_guidance(stage: str, directory: Path) -> str:
    path = Path(__file__).with_name('task_skills') / 'opencd-paper-integration' / 'SKILL.md'
    text = path.read_text(encoding='utf-8')
    write_json(directory / ('task-skill-' + stage + '.json'), {
        'name': 'opencd-paper-integration', 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'source': str(path), 'stage': stage, 'scope': 'task_guidance_not_execution_evidence'})
    return '\n\n' + text
