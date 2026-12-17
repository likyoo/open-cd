"""Pinned dependency closure and deterministic package-only source relocation."""

import ast
import hashlib
import posixpath
from pathlib import Path, PurePosixPath


RESOURCE_SUFFIXES = {'.cu', '.cpp', '.c', '.h', '.cuh', '.json', '.yaml', '.yml', '.txt'}


def portable_cuda_flag(value: str) -> str:
    option, separator, argument = value.partition(' ')
    if separator and argument.strip() and option in {
        '--maxrregcount', '-maxrregcount', '-Xptxas', '--ptxas-options',
        '-Xcompiler', '--compiler-options', '-Xlinker', '--linker-options',
        '-ccbin', '--compiler-bindir', '-gencode', '--generate-code',
    }:
        return option + '=' + argument.strip()
    return value


def safe_relative(name: str) -> bool:
    if not isinstance(name, str):
        return False
    path = PurePosixPath(name)
    return (isinstance(name, str) and bool(name) and '\\' not in name and ':' not in name
            and not path.is_absolute() and '..' not in path.parts and path.as_posix() == name)


def collect_dependencies(entry: str, sources: dict, available: set[str], fetch) -> dict[str, str]:
    if entry not in available or not safe_relative(entry):
        raise ValueError('Pinned author entry missing from repository inventory')
    result = {}
    roots = {p.split('/')[0].removesuffix('.py') for p in available}
    def module_file(parts):
        stem = '/'.join(parts)
        return next((p for p in (stem + '.py', stem + '/__init__.py') if p in available), None)
    def visit(path):
        if path in result:
            return
        if not safe_relative(path):
            raise ValueError('Unsafe author dependency path')
        if path not in sources:
            sources[path] = fetch(path)
        result[path] = sources[path]
        # Keep actual package initializers, including their imports.
        for parent in PurePosixPath(path).parents:
            initializer = (parent / '__init__.py').as_posix()
            if initializer in available and initializer != path:
                visit(initializer)
        if path.endswith('.py'):
            tree = ast.parse(sources[path])
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        target = module_file(alias.name.split('.'))
                        if target:
                            visit(target)
                        elif alias.name.split('.')[0] in roots and not any(p.startswith(alias.name.replace('.', '/') + '/') for p in available):
                            raise ValueError('Missing internal author module: ' + alias.name)
                elif isinstance(node, ast.ImportFrom):
                    base = list(PurePosixPath(path).parts[:-1])
                    if node.level:
                        if node.level > len(base) + 1:
                            raise ValueError('Relative import escapes author package')
                        base = base[:len(base)-node.level+1]
                    else:
                        base = []
                    parts = base + (node.module.split('.') if node.module else [])
                    target = module_file(parts)
                    if target:
                        visit(target)
                    elif (node.level or parts and parts[0] in roots) and node.module and not any(p.startswith('/'.join(parts) + '/') for p in available):
                        raise ValueError('Missing internal author module: ' + '.'.join(parts))
                    for alias in node.names:
                        target = module_file(parts + [alias.name])
                        if target:
                            visit(target)
                elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    terminal = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
                    if terminal in {'__import__', 'import_module'} and node.args[0].value.split('.')[0] in roots:
                        raise ValueError('Dynamic internal imports require an explicit source-layout adapter')
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    value = node.value
                    if PurePosixPath(value).suffix in RESOURCE_SUFFIXES:
                        target = next((p for p in (value, posixpath.normpath(str(PurePosixPath(path).parent / value))) if p in available and safe_relative(p)), None)
                        if target:
                            visit(target)
                        elif PurePosixPath(value).suffix in {'.cu', '.cpp', '.cuh'}:
                            raise ValueError('Missing native source referenced by author: ' + value)
        else:
            # Local quoted headers are dependencies; framework/system headers stay external.
            import re
            for include in re.findall(r'#\s*include\s*"([^"]+)"', sources[path]):
                target = posixpath.normpath(str(PurePosixPath(path).parent / include))
                if target in available and safe_relative(target):
                    visit(target)
    visit(entry)
    return result


def relocate_source(path: str, source: str, inventory: set[str], *, reference: bool = False) -> str:
    tree = ast.parse(source)
    cuda_flags = {id(flag) for node in ast.walk(tree)
                  if isinstance(node, ast.keyword) and node.arg == 'extra_cuda_cflags'
                  and isinstance(node.value, (ast.List, ast.Tuple))
                  for flag in node.value.elts if isinstance(flag, ast.Constant) and isinstance(flag.value, str)}
    roots = {p.split('/')[0].removesuffix('.py') for p in inventory}
    package = list(PurePosixPath(path).parts[:-1])
    def relative(parts, names):
        shared = 0
        for a, b in zip(package, parts):
            if a != b:
                break
            shared += 1
        return ast.ImportFrom(module='.'.join(parts[shared:]) or None, names=names, level=len(package)-shared+1)
    replacements = []
    resource_used = False
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode('utf-8')))
    for node in ast.walk(tree):
        new = None
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split('.')[0] in roots:
            new = ast.unparse(relative(node.module.split('.'), node.names))
        elif isinstance(node, ast.Import):
            pieces = []
            changed = False
            for alias in node.names:
                parts = alias.name.split('.')
                if parts[0] not in roots:
                    pieces.append(ast.unparse(ast.Import(names=[alias])))
                    continue
                changed = True
                if alias.asname or len(parts) == 1:
                    pieces.append(ast.unparse(relative(parts[:-1], [ast.alias(name=parts[-1], asname=alias.asname)])))
                else:
                    pieces.append(ast.unparse(relative([], [ast.alias(name=parts[0])])) )
                    pieces.append(ast.unparse(relative(parts[:-1], [ast.alias(name=parts[-1], asname='_author_import_' + str(node.lineno))])))
            if changed:
                new = ('\n' + ' '*node.col_offset).join(pieces)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            target = next((p for p in (node.value, posixpath.normpath(str(PurePosixPath(path).parent / node.value))) if p in inventory and PurePosixPath(p).suffix in RESOURCE_SUFFIXES), None)
            if target:
                resource_used = True
                new = f"str(_author_pathlib.Path(__file__).resolve().parents[{len(package)}] / {target!r})"
            elif id(node) in cuda_flags and portable_cuda_flag(node.value) != node.value:
                new = repr(portable_cuda_flag(node.value))
        if new is not None:
            start = offsets[node.lineno-1] + node.col_offset
            end = offsets[node.end_lineno-1] + node.end_col_offset
            replacements.append((start, end, new.encode('utf-8')))
    data = source.encode('utf-8')
    for start, end, new in sorted(replacements, reverse=True):
        data = data[:start] + new + data[end:]
    result = data.decode('utf-8')
    if resource_used:
        # Insert after docstring/future imports, not before encoding/future declarations.
        parsed = ast.parse(result)
        insertion = 0
        for node in parsed.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) or isinstance(node, ast.ImportFrom) and node.module == '__future__':
                insertion = node.end_lineno
            else:
                break
        rows = result.splitlines(keepends=True)
        rows.insert(insertion, 'import pathlib as _author_pathlib\n')
        result = ''.join(rows)
    result = result.replace('from torchvision.models.utils import load_state_dict_from_url', 'from torch.hub import load_state_dict_from_url')
    result = result.replace('from timm.layers import trunc_normal_', 'from torch.nn.init import trunc_normal_')
    rows = result.splitlines(keepends=True)
    changes = [n.value for n in ast.walk(ast.parse(result)) if isinstance(n, ast.keyword) and n.arg == 'pretrained' and isinstance(n.value, ast.Constant) and n.value.value is True]
    for node in sorted(changes, key=lambda n:(n.lineno, n.col_offset), reverse=True):
        row = rows[node.lineno-1].encode('utf-8')
        value = b'False' if reference else b"(__import__('os').environ.get('OPENCD_ENGINEERING_INIT') != 'random')"
        rows[node.lineno-1] = (row[:node.col_offset] + value + row[node.end_col_offset:]).decode('utf-8')
    return ''.join(rows)


def package_files(graph: dict[str, str], *, prefix: str = 'author_model') -> tuple[dict, dict]:
    inventory = set(graph)
    files = {}
    receipts = {}
    for path, original in graph.items():
        name = prefix + '/' + path
        content = relocate_source(path, original, inventory) if path.endswith('.py') else original
        files[name] = content
        receipts[name] = {'author_path': path, 'original_sha256': hashlib.sha256(original.encode()).hexdigest(),
                          'compatible_sha256': hashlib.sha256(content.encode()).hexdigest()}
        for parent in PurePosixPath(name).parents:
            if str(parent) != '.':
                files.setdefault((parent / '__init__.py').as_posix(), '')
    return files, receipts
