"""Shared safe inventory for flat legacy and source-layout candidates."""

from pathlib import Path

from .author_dependencies import RESOURCE_SUFFIXES, safe_relative


def candidate_paths(project: Path) -> dict[str, Path]:
    if project.is_symlink():
        raise ValueError('Candidate directory may not be a symlink')
    found = {}
    for path in project.rglob('*'):
        if path.is_symlink():
            raise ValueError('Candidate symlinks are not supported')
        if path.is_file() and not ('__pycache__' in path.parts and path.suffix == '.pyc'):
            name = path.relative_to(project).as_posix()
            if not safe_relative(name) or path.suffix not in RESOURCE_SUFFIXES | {'.py'}:
                raise ValueError('Unsupported candidate artifact: ' + name)
            found[name] = path
    return found
