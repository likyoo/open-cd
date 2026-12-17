"""Extract a source-bound pure loss and its local dependencies without executing source."""

import ast
import builtins


def extract_loss(source: str, name: str) -> str:
    tree = ast.parse(source)
    definitions = {}
    imports = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            definitions[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    definitions[target.id] = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            module = node.module if isinstance(node, ast.ImportFrom) else None
            for alias in node.names:
                root = (module or alias.name).split('.')[0]
                if root in {'torch', 'numpy', 'math'} and not getattr(node, 'level', 0):
                    imports[alias.asname or (alias.name if module else alias.name.split('.')[0])] = node
    if name not in definitions or not isinstance(definitions[name], (ast.FunctionDef, ast.ClassDef)):
        raise ValueError('Author loss function/class not found')
    selected = set()
    visiting = set()
    def visit(symbol):
        if symbol in selected:
            return
        if symbol in visiting:
            raise ValueError('Recursive author loss dependencies are unsupported')
        if symbol in imports:
            selected.add(symbol)
            return
        if symbol not in definitions:
            raise ValueError('Author loss has unsupported external dependencies: ' + symbol)
        visiting.add(symbol)
        node = definitions[symbol]
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            ast.literal_eval(node.value)
        for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
            func = call.func
            terminal = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ''
            if isinstance(node, ast.FunctionDef) and terminal == symbol:
                raise ValueError('Recursive author loss dependencies are unsupported')
            if terminal in {'eval', 'exec', 'open', '__import__', 'load', 'save', 'load_state_dict_from_url', 'system', 'popen'} or terminal.startswith('download'):
                raise ValueError('Author loss may not perform I/O or dynamic execution')
        local = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        local |= {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}
        local |= {n.name for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        loaded = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        for dependency in sorted(loaded - local - set(dir(builtins))):
            visit(dependency)
        visiting.remove(symbol)
        selected.add(symbol)
    visit(name)
    nodes = {id(imports[s] if s in imports else definitions[s]) for s in selected}
    return '\n\n'.join(ast.get_source_segment(source, node) for node in tree.body if id(node) in nodes) + '\n'


def loss_target(spec: dict, labels):
    if spec.get('target_layout') == 'N1HW':
        labels = labels.unsqueeze(1) if labels.ndim == 3 else labels
    elif spec.get('target_layout') == 'NHW':
        labels = labels.squeeze(1) if labels.ndim == 4 else labels
    if spec.get('target_dtype') == 'float':
        labels = labels.float()
    elif spec.get('target_dtype') == 'long':
        labels = labels.long()
    return labels
