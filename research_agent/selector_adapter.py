from .experience import advice
from .task_skills import task_guidance
"""Bind a published model-free selector to Open-CD's training dataset."""

import ast
import hashlib
import json
import inspect
import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from .repository import fetch_source

from .discovery import write_json


class SelectorBindingUnavailable(ValueError):
    pass


def is_data_selector(plan: dict) -> bool:
    text=' '.join(str(plan.get(k,'')) for k in ('mechanism','adapter'))
    return bool(re.search(r'data[ -]?(selection|prun)|coreset|training[ -]?(subset|sample).*select|数据选择|样本选择|数据剪枝|核心集',text,re.I))


def sample_mapping(author_paths: list, target_paths: list) -> list[int]:
    author = [Path(p).stem for p in author_paths]
    target = [Path(p).stem for p in target_paths]
    if len(set(author)) != len(author) or len(set(target)) != len(target):
        raise ValueError('Ambiguous duplicate sample ids')
    if not author or set(author) != set(target):
        raise ValueError('Author and target sample sets differ')
    positions = {key: index for index, key in enumerate(target)}
    return [positions[key] for key in author]


def torchvision_assets(sources: dict) -> list[tuple[str, str]]:
    found = set()
    for path, text in sources.items():
        if not path.endswith('.py'):
            continue
        tree = ast.parse(text)
        aliases = {alias.asname or alias.name for node in tree.body if isinstance(node, ast.Import)
                   for alias in node.names if alias.name == 'torchvision.models'}
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == 'weights':
                value = node.value
                if (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Attribute)
                    and isinstance(value.value.value, ast.Name) and value.value.value.id in aliases):
                    found.add((value.value.attr, value.attr))
    return sorted(found)


def prepare_torchvision_assets(requirements: list) -> None:
    import hashlib
    import json
    import os
    import re
    import shutil
    from pathlib import Path
    from urllib.parse import urlsplit
    from uuid import uuid4
    if not requirements:
        return
    raw = os.environ.get('OPENCD_FEATURE_WEIGHTS')
    if not raw or not Path(raw).is_file():
        raise ValueError('Required author feature weights must be supplied locally via OPENCD_FEATURE_WEIGHTS')
    source = Path(raw).resolve()
    value = hashlib.sha256(source.read_bytes()).hexdigest()
    import torch
    import torchvision.models as models
    facts = []
    for enum_name, member in requirements:
        weight = getattr(getattr(models, enum_name), member)
        filename = Path(urlsplit(weight.url).path).name
        prefix = re.search(r'-([a-f0-9]{8,64})\.', filename)
        if prefix is None or not value.startswith(prefix.group(1)):
            raise ValueError('Configured feature weight differs from the author torchvision asset')
        target = Path(torch.hub.get_dir()) / 'checkpoints' / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != value:
            temporary = target.with_name(uuid4().hex + '.tmp')
            shutil.copyfile(source, temporary)
            temporary.replace(target)
        facts.append(dict(enum=enum_name, member=member, url=weight.url, sha256=value, source=str(source)))
    if os.environ.get('OPENCD_FEATURE_ASSET_REPORT'):
        Path(os.environ['OPENCD_FEATURE_ASSET_REPORT']).write_text(json.dumps(facts), encoding='utf-8')


def frozen_selection(signature: dict, compute) -> list[int]:
    import hashlib
    import json
    import os
    from pathlib import Path
    from uuid import uuid4
    filename = os.environ.get('OPENCD_SELECTION_FILE')
    signature = dict(signature, execution_context=os.environ.get('OPENCD_SELECTION_CONTEXT'))
    if not filename:
        return compute()
    path = Path(filename)
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if saved.get('signature') != signature:
            raise ValueError('Frozen selection belongs to different inputs or source')
        return saved['indices']
    indices = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(uuid4().hex + '.tmp')
    temporary.write_text(json.dumps({'signature': signature, 'indices': indices}), encoding='utf-8')
    temporary.replace(path)
    return indices


def _resolve_constant(node, tree, registry_path: str | None, sources: dict | None):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        pass
    if not isinstance(node, ast.Name):
        raise ValueError('Unsupported non-literal preset keyword')
    # Resolve module-level literal assignment in the registry file itself
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == node.id:
                    return ast.literal_eval(stmt.value)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == node.id and stmt.value is not None:
            return ast.literal_eval(stmt.value)
    # Resolve literal constant imported from a sibling module already in sources
    if registry_path and sources:
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.level == 1 and stmt.module:
                for alias in stmt.names:
                    if (alias.asname or alias.name) == node.id:
                        mod_path = str(PurePosixPath(registry_path).parent / (stmt.module.replace('.', '/') + '.py'))
                        if mod_path in sources:
                            mod_tree = ast.parse(sources[mod_path])
                            for mstmt in mod_tree.body:
                                if isinstance(mstmt, ast.Assign):
                                    for target in mstmt.targets:
                                        if isinstance(target, ast.Name) and target.id == alias.name:
                                            return ast.literal_eval(mstmt.value)
                                elif isinstance(mstmt, ast.AnnAssign) and isinstance(mstmt.target, ast.Name) and mstmt.target.id == alias.name and mstmt.value is not None:
                                    return ast.literal_eval(mstmt.value)
    raise ValueError(f'Unresolvable preset constant: {node.id}')


def _factory_call(factory, tree, registry_path: str | None = None, sources: dict | None = None):
    vararg_name = None
    kwarg_name = None
    if isinstance(factory, ast.Lambda):
        if factory.args.args or factory.args.posonlyargs or factory.args.kwonlyargs:
            return None
        vararg_name = factory.args.vararg.arg if factory.args.vararg else None
        kwarg_name = factory.args.kwarg.arg if factory.args.kwarg else None
        factory = factory.body
    elif isinstance(factory, ast.Name):
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == factory.id]
        if functions:
            function = functions[0]
            body = [n for n in function.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
            if function.args.args or function.args.posonlyargs or function.args.kwonlyargs or len(body) != 1 or not isinstance(body[0], ast.Return):
                return None
            vararg_name = function.args.vararg.arg if function.args.vararg else None
            kwarg_name = function.args.kwarg.arg if function.args.kwarg else None
            factory = body[0].value
        else:
            factory = ast.Call(func=factory, args=[], keywords=[])
    if not isinstance(factory, ast.Call) or not isinstance(factory.func, ast.Name):
        return None
    for arg in factory.args:
        if not (vararg_name and isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name) and arg.value.id == vararg_name):
            return None
    kwargs = {}
    for kw in factory.keywords:
        if kw.arg is None:
            if not (kwarg_name and isinstance(kw.value, ast.Name) and kw.value.id == kwarg_name):
                return None
            continue
        try:
            kwargs[kw.arg] = _resolve_constant(kw.value, tree, registry_path, sources)
        except (ValueError, TypeError):
            return None
    return factory.func.id, kwargs


def registry_binding(spec: dict, sources: dict) -> dict | None:
    datasets = ast.parse(sources.get('datasets/__init__.py', ''))
    matches = [(node.module, alias.name) for node in datasets.body if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module
               for alias in node.names if re.sub(r'[^a-z0-9]', '', alias.name.lower()) == 'levircddataset']
    if len(matches) != 1 or spec.get('registry_path') not in sources:
        return None
    module_path, symbol = matches[0]
    tree = ast.parse(sources[spec['registry_path']])
    bindings = []
    for table in ast.walk(tree):
        if not isinstance(table, ast.Dict):
            continue
        for key, value in zip(table.keys, table.values):
            if not isinstance(key, ast.Constant) or key.value != spec.get('key'):
                continue
            factories = [v for k, v in zip(value.keys, value.values) if isinstance(k, ast.Constant) and k.value == 'factory'] if isinstance(value, ast.Dict) else [value]
            if len(factories) != 1:
                continue
            call = _factory_call(factories[0], tree, spec['registry_path'], sources)
            if call is None:
                continue
            name, kwargs = call
            imports = [(n, alias) for n in tree.body if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module
                       for alias in n.names if (alias.asname or alias.name) == name]
            if len(imports) != 1:
                continue
            node, alias = imports[0]
            path = str(PurePosixPath(spec['registry_path']).parent / (node.module.replace('.', '/') + '.py'))
            bindings.append(dict(spec, class_name=alias.name, class_path=path, kwargs=kwargs,
                                 dataset_path='datasets/' + module_path.replace('.', '/') + '.py', dataset_class=symbol))
    return bindings[0] if len(bindings) == 1 else None


def binding(plan: dict, sources: dict, memory: str = '') -> dict | None:
    # Resolve the target dataset implementation before asking whether its interface is supported.
    if is_data_selector(plan):
        for path in ['datasets/__init__.py']:
            if path not in sources:
                sources[path]=fetch_source(f"https://raw.githubusercontent.com/{plan['repo']}/{plan['commit']}/{quote(path)}",timeout=30).content.decode('utf-8-sig')
        tree=ast.parse(sources['datasets/__init__.py'])
        for node in tree.body:
            if isinstance(node,ast.ImportFrom) and node.level==1 and node.module and any(re.sub(r'[^a-z0-9]','',a.name.lower())=='levircddataset' for a in node.names):
                path='datasets/'+node.module.replace('.','/')+'.py'
                if path not in sources:
                    sources[path]=fetch_source(f"https://raw.githubusercontent.com/{plan['repo']}/{plan['commit']}/{quote(path)}",timeout=30).content.decode('utf-8-sig')
    registries = {}
    selector_plan = is_data_selector(plan) or 'select' in plan.get('mechanism', '').lower()
    for name, text in sources.items():
        if not name.endswith('.py') or not selector_plan:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        if any(isinstance(node, ast.Dict) for node in ast.walk(tree)):
            registries[name] = text
    if not registries:
        return None
    # A unique exact target-dataset preset already cited by source study needs no second model guess.
    referenced=[]
    for registry_path,text in registries.items():
        for table in ast.walk(ast.parse(text)):
            if isinstance(table,ast.Dict):
                for key,value in zip(table.keys,table.values):
                    if (isinstance(key,ast.Constant) and isinstance(key.value,str) and isinstance(value,ast.Dict)
                        and key.value in plan.get('adapter','') and 'levir' in key.value.lower()):
                        exact=registry_binding({'registry_path':registry_path,'key':key.value},sources)
                        if exact:
                            referenced.append(exact)
    if len(referenced)==1:
        return referenced[0]
    prompt = """Can this paper's principal contribution be integrated by calling an author class's select(dataset)
for paired LEVIR images? Only use this template if the original author registry contains its exact public constructor
as a zero-argument or forwarding (*args, **kw) lambda/function returning a class with literal/constant preset keywords, or a direct imported class reference. Dataset class must provide .samples with sorted paths
and accept root,split. Reply JSON supported boolean. If true give registry_path, key (the exact paper variant),
class_path, dataset_path and dataset_class. Choose the published LEVIR preset, not a baseline. Give bare paths. No code."""
    from litellm import completion
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model_name
    cfg = get_config_from_spec("mini.yaml").get("model", {})
    data = {"paper":plan["paper"], "mechanism":plan["mechanism"],"registries":registries,"dataset_sources":{p:t for p,t in sources.items() if p.startswith('datasets/')},"files_read":list(sources)}
    prompt += memory
    reply = completion(model=get_model_name(config=cfg),messages=[{"role":"system","content":prompt},
                       {"role":"user","content":json.dumps(data)}],**(cfg.get("model_kwargs",{}) |
                       {"temperature":0,"timeout":120,"response_format":{"type":"json_object"}}))
    spec = json.loads(reply.choices[0].message.content)
    if spec.get("supported") is not True:
        return None
    return registry_binding(spec,sources)


def modules(spec: dict, plan: dict, sources: dict) -> dict:
    result = {}
    def visit(path: str):
        if not re.fullmatch(r"(?:[a-zA-Z_]\w*/)*[a-zA-Z_]\w*\.py",path):
            raise ValueError("Invalid author module path")
        name = PurePosixPath(path).name
        if path not in sources:
            reply=fetch_source(f"https://raw.githubusercontent.com/{plan['repo']}/{plan['commit']}/{quote(path)}",timeout=30)
            sources[path]=reply.content.decode("utf-8-sig")
        content=sources[path]
        if name in result:
            if result[name] != content:
                raise ValueError("Ambiguous author module names")
            return
        result[name]=content
        for node in ast.walk(ast.parse(content)):
            if isinstance(node,ast.ImportFrom) and node.level:
                if node.level != 1 or not node.module or "." in node.module:
                    raise ValueError("Unsupported nested author dependency")
                visit(str(PurePosixPath(path).parent/(node.module+".py")))
    for path, symbol in [(spec["class_path"],spec["class_name"]),(spec["dataset_path"],spec["dataset_class"])]:
        visit(path)
        classes = [n.name for n in ast.parse(sources[path]).body if isinstance(n,ast.ClassDef)]
        if path == spec["dataset_path"] and symbol not in classes and len(classes)==1:
            spec["dataset_class"]=classes[0]
            continue
        if symbol not in classes:
            raise ValueError("Author class missing: "+symbol)
    return result


def generate_selector(plan: dict, checkout: Path, directory: Path, slug: str, settings: dict, *, emit=None, verified_binding: dict | None = None) -> dict | None:
    sources=json.loads((directory/"source-excerpts.json").read_text(encoding="utf-8"))
    spec=verified_binding if verified_binding is not None else binding(plan,sources,advice('candidate',directory)+task_guidance('candidate',directory))
    if verified_binding is not None:
        exact=registry_binding(verified_binding,sources)
        if exact is None or any(exact.get(k)!=verified_binding.get(k) for k in ('class_name','class_path','dataset_path','dataset_class','kwargs')):
            raise ValueError('Replayed selector binding differs from pinned registry')
    if not spec:
        if is_data_selector(plan):
            write_json(directory/'source-excerpts.json',sources)
            write_json(directory/'adapter-gap.json', {'category': 'adapter_binding_unavailable', 'recoverable': True, 'core_policy': 'preserve_author_algorithm', 'required_interface': 'source-bound constructor and select(dataset)', 'files_inspected': sorted(sources)})
            raise SelectorBindingUnavailable('已确认是数据选择方法，但尚未绑定作者注册表、目标数据集与选择器构造；禁止退回通用代码生成重写算法。请核查源码接口。')
        return None
    if emit:
        emit("候选起草 · 绑定作者选择器", f"{spec['class_name']} · {spec['key']}")
    files=modules(spec,plan,sources)
    feature_assets = torchvision_assets({name: text for name, text in sources.items() if Path(name).name in files})
    original = {name:hashlib.sha256(content.encode("utf-8")).hexdigest() for name,content in files.items()}
    folder="projects/"+re.sub(r"[^a-zA-Z0-9_]","_",slug)
    package=folder.replace("/",".")
    dataset=PurePosixPath(spec["dataset_path"]).stem
    selector=PurePosixPath(spec["class_path"]).stem
    adapter=f"""import math
import json
import os
from pathlib import Path

import numpy as np
from opencd.datasets import LEVIR_CD_Dataset
from opencd.registry import DATASETS
from .{dataset} import {spec['dataset_class']} as AuthorDataset
from .{selector} import {spec['class_name']} as AuthorSelector


@DATASETS.register_module()
class PaperSubsetDataset(LEVIR_CD_Dataset):
    def __init__(self, selection, keep_ratio=0.1, selection_seed=42, **kwargs):
        self.selection = selection
        self.keep_ratio = keep_ratio
        self.selection_seed = selection_seed
        super().__init__(**kwargs)

    def load_data_list(self):
        rows = super().load_data_list()
        paired = AuthorDataset(self.data_root, split='train')
        mapping = sample_mapping(paired.samples, [row['img_path'][0] for row in rows])
        if os.environ.get('OPENCD_ALIGNMENT_REPORT'):
            Path(os.environ['OPENCD_ALIGNMENT_REPORT']).write_text(json.dumps(dict(
                author_ids=[Path(p).stem for p in paired.samples],
                target_ids=[Path(row['img_path'][0]).stem for row in rows], mapping=mapping)), encoding='utf-8')
        count = max(1, math.ceil(len(rows) * self.keep_ratio))
        def compute_indices():
            if self.selection == 'paper':
                prepare_torchvision_assets({feature_assets!r})
                algorithm = AuthorSelector(keep_ratio=self.keep_ratio, seed=self.selection_seed,
                                           device='cuda', num_workers=0, batch_size=2, **{spec['kwargs']!r})
                indices = algorithm.select(paired)
                indices = list(indices)
                if any((not isinstance(i, (int, np.integer)) or isinstance(i, bool)) or not 0 <= int(i) < len(mapping) for i in indices):
                    raise ValueError('Invalid author sample index')
                indices = [mapping[int(i)] for i in indices]
            else:
                indices = np.random.default_rng(self.selection_seed).choice(len(rows), count, replace=False)
            indices = [int(i) for i in indices]
            if len(set(indices)) != count or len(indices) != count or not all(0 <= i < len(rows) for i in indices):
                raise ValueError('Invalid selected training indices')
            return indices
        indices = frozen_selection(dict(author_ids=[Path(p).stem for p in paired.samples],
            target_ids=[Path(row['img_path'][0]).stem for row in rows], selection=self.selection,
            keep_ratio=self.keep_ratio, seed=self.selection_seed), compute_indices)
        if len(set(indices)) != count or len(indices) != count or any(type(i) is not int or not 0 <= i < len(rows) for i in indices):
            raise ValueError('Frozen selection contains invalid indices')
        return [rows[i] for i in indices]
"""
    adapter = adapter.replace("@DATASETS.register_module()", inspect.getsource(sample_mapping) + "\n\n" + inspect.getsource(frozen_selection) + "\n\n" + inspect.getsource(prepare_torchvision_assets) + "\n\n@DATASETS.register_module()")
    files.update({"__init__.py":"","selection.py":adapter})
    for name, strategy in (("candidate","paper"),("control","random")):
        files[name+".py"] = f"""_base_ = '../../configs/bit/bit_r18_256x256_40k_levircd.py'
custom_imports = dict(imports=['{package}.selection'], allow_failed_imports=False)
data_root = '{{{{$OPENCD_DATA_ROOT:data/LEVIR-CD}}}}'
model = dict(pretrained=None)
test_pipeline = [dict(type='MultiImgLoadImageFromFile'),dict(type='MultiImgLoadAnnotations'),dict(type='MultiImgPackSegInputs')]
train_dataloader = dict(batch_size=2,num_workers=0,persistent_workers=False,
    sampler=dict(_delete_=True,type='DefaultSampler',shuffle=True),
    dataset=dict(type='PaperSubsetDataset',data_root=data_root,selection='{strategy}'))
val_dataloader = dict(batch_size=1,num_workers=0,persistent_workers=False,
    dataset=dict(data_root=data_root,pipeline=test_pipeline))
test_dataloader = dict(batch_size=1,num_workers=0,persistent_workers=False,
    dataset=dict(data_root=data_root,pipeline=test_pipeline))
train_cfg = dict(_delete_=True,type='EpochBasedTrainLoop',max_epochs=1,val_interval=1)
param_scheduler = []
default_hooks = dict(checkpoint=dict(by_epoch=True,interval=1), logger=dict(interval=50,log_metric_by_epoch=True))
randomness = dict(seed=42,deterministic=False)
"""
    destination=checkout/folder
    destination.mkdir(parents=True,exist_ok=False)
    for name, content in files.items():
        (destination/name).write_text(content,encoding="utf-8")
        if emit:
            emit("候选起草 · 已写入文件", destination / name)
    manifest={"directory":folder,"files":sorted(files),"author_binding":spec,
              "verified_author_files":original, "feature_asset_requirements":feature_assets,
              "integration_contract":{"core_policy":"verbatim_author_source","author_repo":plan['repo'],"author_commit":plan['commit'],
                  "core_files":sorted(original),"adapter_files":sorted(set(files)-set(original)),
                  "adapter_generator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "adapter_hashes":{n:hashlib.sha256((destination/n).read_bytes()).hexdigest() for n in set(files)-set(original)},
                  "forbidden_changes":["scoring_formula","normalization_scope","iteration_recomputation","selection_order"]},
              "mechanism":plan["mechanism"],"limitations":"Data-selection engineering acceptance only: complete LEVIR training pool, author selector, equal-size random control, one epoch on each selected subset and complete validation/test splits. Not paper performance reproduction; full paper-protocol training requires an explicit user request.",
              "source_hashes":{n:hashlib.sha256((destination/n).read_bytes()).hexdigest() for n in files}}
    from .glue_repair import glue_contract
    manifest['repair_contract'] = glue_contract(files, set(original))
    write_json(directory/"candidate.json",manifest)
    write_json(directory/"source-excerpts.json",sources)
    return manifest
