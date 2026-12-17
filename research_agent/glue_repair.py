"""Explicit repair authority for generated glue, with pinned core and protocol invariants."""

import ast
import hashlib
import os


def glue_contract(files: dict[str, str], core: set[str]) -> dict:
    return {'version':1, 'core_hashes':{name:hashlib.sha256(files[name].encode()).hexdigest() for name in core if name in files},
            'glue_files':sorted(set(files)-core), 'policy':'generated_glue_only_source_bound_v1'}


def validate_glue_change(candidate: dict, name: str, before: str, after: str) -> bool:
    if os.environ.get('OPENCD_GLUE_REPAIR','1') == '0':
        return False
    contract = candidate.get('repair_contract')
    if not contract or contract.get('version') != 1 or name not in contract.get('glue_files', []):
        return False
    if name in contract.get('core_hashes', {}) or name in candidate.get('source_receipts', {}) or name in candidate.get('verified_author_files', {}):
        raise ValueError('Author core is immutable during glue repair')
    if name in {'candidate.py','control.py','training_loss.py'} or name.startswith('author_model/'):
        return False
    network_name = candidate.get('runtime_protocol', {}).get('author', {}).get('network_path', 'network').split('.')[-1]
    def constructors(text):
        return [ast.dump(node, include_attributes=False) for node in ast.walk(ast.parse(text))
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and any(
                    isinstance(target, ast.Attribute) and target.attr == network_name
                    for target in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
    if constructors(before) != constructors(after):
        raise ValueError('Glue repair cannot replace the bound author network constructor')
    for node in ast.walk(ast.parse(after)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module or ''] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            if any(m.split('.')[0] in {'subprocess','socket','requests','urllib','http','shutil','ctypes'} for m in modules):
                raise ValueError('Glue repair cannot introduce network, shell or system operations')
        if isinstance(node, ast.Call):
            terminal = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
            if terminal in {'exec','eval','__import__','system','popen','load_state_dict','save','manual_seed'}:
                raise ValueError('Glue repair cannot change execution or checkpoint policy')
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.lower() in {'cuda out of memory','complete_task_and_submit_final_output'}:
            raise ValueError('Glue cannot fabricate tool observations')
    old_classes = {n.name for n in ast.parse(before).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    new_classes = {n.name for n in ast.parse(after).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    if old_classes != new_classes:
        raise ValueError('Glue repair must preserve public definitions')
    return True


def verify_repair_core(candidate: dict, files: dict) -> None:
    for name, expected in candidate.get('repair_contract', {}).get('core_hashes', {}).items():
        if name not in files or hashlib.sha256(files[name].encode()).hexdigest() != expected:
            raise ValueError('Protected author core changed: '+name)
