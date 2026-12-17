import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from research_agent.author_dependencies import collect_dependencies, package_files, safe_relative
from research_agent.candidate_tree import candidate_paths
from research_agent.paper_harness import source_hashes


def test_real_imports_preserve_internal_packages_resources_and_isolation(tmp_path):
    source = {
        'model/main.py': 'from model.util import VALUE\nimport model.util\nfrom other.util import OTHER\nfrom pathlib import Path\nRESOURCE="model/cuda/kernel.cu"\nclass Network:\n    value=VALUE+OTHER+model.util.VALUE\n    resource=Path(RESOURCE).read_text()\n',
        'model/util.py': 'VALUE=7\n', 'other/util.py': 'OTHER=11\n',
        'model/cuda/kernel.cu': '// exact native source\n'}
    graph = collect_dependencies('model/main.py', dict(source), set(source), lambda p: source[p])
    assert set(graph) == set(source)
    for number in (1, 2):
        files, receipts = package_files(graph)
        project = tmp_path / str(number)
        for name, text in files.items():
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            if name.endswith('.py'):
                compile(text, name, 'exec')
        namespace = '_package_closure_' + str(number)
        module = ModuleType(namespace)
        module.__path__ = [str(project)]
        sys.modules[namespace] = module
        imported = importlib.import_module(namespace + '.author_model.model.main')
        assert imported.Network.value == 25 and imported.Network.resource == source['model/cuda/kernel.cu']
        assert receipts['author_model/model/cuda/kernel.cu']['original_sha256'] == hashlib.sha256(source['model/cuda/kernel.cu'].encode()).hexdigest()
    assert sys.modules['_package_closure_1.author_model.model.main'] is not sys.modules['_package_closure_2.author_model.model.main']


def test_dependency_closure_fetches_from_real_local_inventory_and_rejects_missing_native(tmp_path):
    files = {'pkg/main.py': 'from .helper import VALUE\nKERNEL="pkg/kernel.cpp"\n',
             'pkg/helper.py': 'VALUE=3', 'pkg/kernel.cpp': '// cpp\n'}
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    available = set(files)
    result = collect_dependencies('pkg/main.py', {'pkg/main.py': files['pkg/main.py']}, available,
                                  lambda name: (tmp_path / name).read_text())
    assert result == files
    with pytest.raises(ValueError, match='native source'):
        collect_dependencies('pkg/main.py', {}, available - {'pkg/kernel.cpp'}, lambda name: (tmp_path / name).read_text())
    with pytest.raises(ValueError, match='internal author module'):
        collect_dependencies('pkg/main.py', {'pkg/main.py': 'from pkg.missing import VALUE'}, available, lambda name: '')


def test_nested_candidate_inventory_hashes_native_sources_and_rejects_extra_files(tmp_path):
    project = tmp_path / 'projects' / 'test'
    (project / 'author_model' / 'cuda').mkdir(parents=True)
    (project / 'main.py').write_text('VALUE=1')
    native = project / 'author_model/cuda/kernel.cu'
    native.write_text('// original')
    candidate = {'directory': 'projects/test', 'files': ['main.py', 'author_model/cuda/kernel.cu']}
    old = source_hashes(tmp_path, candidate)
    native.write_text('// changed')
    assert source_hashes(tmp_path, candidate)['author_model/cuda/kernel.cu'] != old['author_model/cuda/kernel.cu']
    (project / 'unexpected.py').write_text('VALUE=2')
    with pytest.raises(ValueError, match='inventory'):
        source_hashes(tmp_path, candidate)
    for bad in ('../escape.py', '/absolute.py', 'C:/drive.py', 'folder\\file.py', None):
        assert not safe_relative(bad)
