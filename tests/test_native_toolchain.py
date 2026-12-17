import json
import os
from pathlib import Path

import pytest

from research_agent.native_toolchain import NativeToolchainError, ensure_native_toolchain, missing_tools
from research_agent.validation_failure import classify_failure


def test_native_requirements_distinguish_cpu_cuda_and_platform():
    facts = {'platform': 'nt', 'ninja': 'ninja.exe', 'compiler': 'cl.exe'}
    assert missing_tools(facts, False) == []
    assert 'nvcc' in missing_tools(facts, True)[0]
    assert len(missing_tools({'platform': 'nt'}, True)) == 3
    assert 'MSVC' in missing_tools({'platform': 'nt'}, False)[1]
    assert 'C++ compiler' in missing_tools({'platform': 'posix'}, False)
    assert missing_tools(facts | {'nvcc': 'nvcc.exe'}, True) == []


def test_python_candidates_skip_runtime_probe_and_environment_failures_are_classified(tmp_path):
    ensure_native_toolchain({'files': ['candidate.py', 'author_model/model.py']}, tmp_path/'absent.json', {}, tmp_path)
    assert not (tmp_path/'native-toolchain.json').exists()
    assert classify_failure('RuntimeError: Ninja is required to load C++ extensions') == 'environment_error'
    assert classify_failure('Native build toolchain unavailable: CUDA Toolkit nvcc') == 'environment_error'
    assert classify_failure('mat1 and mat2 shapes cannot be multiplied') == 'model_implementation_error'




def test_unlaunchable_runtime_keeps_evidence_and_uses_environment_exception(tmp_path):
    from research_agent.paper_official import official

    runtime = tmp_path/'runtime.json'
    runtime.write_text(json.dumps({'python': str(tmp_path/'missing-python.exe')}), encoding='utf-8')
    output = tmp_path/'validation-1'
    output.mkdir()
    with pytest.raises(NativeToolchainError):
        official({}, tmp_path, {'files': ['kernel.cpp']}, {'runtime': str(runtime)}, output, None)
    facts = json.loads((output/'native-toolchain.json').read_text(encoding='utf-8'))
    assert 'FileNotFoundError' in facts['bootstrap_error']
    assert 'runtime Python build dependencies' in facts['missing'][0]
    assert not (output/'official-manifest.json').exists()
