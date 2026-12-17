"""Source-consumer bindings for selectors that do not use the legacy registry layout."""

import ast


def validate_selector_binding(binding: dict, sources: dict) -> dict:
    if not isinstance(binding,dict) or binding.get('policy')!='pinned_source_consumer_v1':
        raise ValueError('Selector binding needs pinned_source_consumer_v1 policy')
    for path_key, symbol_key in (('class_path','class_name'),('dataset_path','dataset_class')):
        path,symbol=binding.get(path_key),binding.get(symbol_key)
        if path not in sources or not isinstance(symbol,str) or not symbol.isidentifier():
            raise ValueError('Selector/dataset entry must name a pinned source symbol')
        nodes=[n for n in ast.parse(sources[path]).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==symbol]
        if len(nodes)!=1:raise ValueError('Bound author symbol absent or ambiguous')
    if not isinstance(binding.get('kwargs'),dict):raise ValueError('Selector constructor kwargs must be explicit')
    for key in ('constructor','selection','dataset'):
        ref=binding.get('evidence',{}).get(key,{})
        if not isinstance(ref.get('quote'),str) or len(ref['quote'].strip())<12 or ref['quote'] not in sources.get(ref.get('path'),''):
            raise ValueError('Exact source-consumer evidence required for selector '+key)
    return binding


def validate_selector_core(candidate,plan,sources,project):
    from .author_dependencies import package_files
    import hashlib
    binding=validate_selector_binding(candidate['author_binding'],sources)
    receipts=candidate.get('source_receipts',{})
    if not receipts:raise ValueError('Generic selector requires protected source dependency closure')
    graph={}
    for name,row in receipts.items():
        if row['author_commit']!=plan['commit'] or hashlib.sha256(sources[row['author_path']].encode()).hexdigest()!=row['original_sha256']:
            raise ValueError('Selector source identity changed')
        graph[row['author_path']]=sources[row['author_path']]
    expected,_=package_files(graph)
    if any((project/name).read_text(encoding='utf-8')!=text for name,text in expected.items()):
        raise ValueError('Selector core differs from deterministic source relocation')
    for key in ('class_path','dataset_path'):
        if 'author_model/'+binding[key] not in receipts:
            raise ValueError('Selector and author dataset must both be packaged')
