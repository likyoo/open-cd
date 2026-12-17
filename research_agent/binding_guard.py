"""Verify actual adapter imports against pinned author bindings after every repair."""

import ast
from pathlib import Path


def verify_binding_imports(candidate: dict, files: dict[str, str]) -> None:
    expected = []
    if candidate.get('author_binding'):
        spec = candidate['author_binding']
        expected.append(('selection.py', 'AuthorSelector', spec.get('selector_entry_module', 'author_model.'+spec['class_path'].removesuffix('.py').replace('/','.') if spec.get('policy')=='pinned_source_consumer_v1' else Path(spec['class_path']).stem), spec['class_name']))
        expected.append(('selection.py', 'AuthorDataset', spec.get('dataset_entry_module', 'author_model.'+spec['dataset_path'].removesuffix('.py').replace('/','.') if spec.get('policy')=='pinned_source_consumer_v1' else Path(spec['dataset_path']).stem), spec['dataset_class']))
    if candidate.get('pair_binding'):
        path, symbol = candidate['pair_binding']['key'].split('@')
        expected.append(('backbone.py', symbol, candidate['pair_binding'].get('entry_module', Path(path).stem), symbol))
    if candidate.get('runtime_protocol'):
        spec = candidate['runtime_protocol']['author']
        path, symbol = spec['key'].split('@')
        expected.append((spec.get('binding_file','backbone.py'), symbol, 'author_model.'+path.removesuffix('.py').replace('/','.'), symbol))
    if candidate.get('author_binding') and 'selection.py' in files:
        calls=[node for node in ast.walk(ast.parse(files['selection.py'])) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='AuthorSelector']
        if candidate.get('adapter_strategy')=='generated_selector_v1':
            if not calls:raise ValueError('Generated selector glue does not call the pinned author selector')
            for call in calls:
                expanded=[ast.literal_eval(k.value) for k in call.keywords if k.arg is None]
                if expanded != [candidate['author_binding']['kwargs']]:
                    raise ValueError('Selector constructor kwargs differ from pinned source binding')
    for filename, local, module, symbol in expected:
        if filename not in files:
            raise ValueError('Bound adapter file missing: ' + filename)
        tree = ast.parse(files[filename])
        matches = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if (alias.asname or alias.name) == local:
                        matches.append((node.level, node.module, alias.name))
            elif isinstance(node, ast.Import):
                if any((alias.asname or alias.name.split('.')[0]) == local for alias in node.names):
                    raise ValueError('Author binding replaced by external import: ' + local)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == local:
                raise ValueError('Author binding reassigned: ' + local)
        if matches != [(1, module, symbol)]:
            raise ValueError('Actual author import differs from pinned binding: ' + local)
