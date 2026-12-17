"""Inspect native build prerequisites in the configured runtime without compiling."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


class NativeToolchainError(RuntimeError):
    """The configured runtime cannot build the author's native extension."""


def missing_tools(facts: dict, cuda: bool) -> list[str]:
    missing = []
    if facts.get('bootstrap_error'):
        missing.append('runtime Python build dependencies: ' + facts['bootstrap_error'])
    if not facts.get('ninja'):
        missing.append('Ninja executable')
    if not facts.get('compiler'):
        missing.append('MSVC cl compiler' if facts.get('platform') == 'nt' else 'C++ compiler')
    if cuda and not facts.get('nvcc'):
        missing.append('CUDA Toolkit nvcc (CUDA runtime libraries alone are insufficient)')
    return missing


def probe(runtime: dict) -> dict:
    sys.path.extend(runtime.get('shared_dependencies', []))
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    facts = {'platform': os.name, 'python': sys.executable, 'ninja': shutil.which('ninja'),
             'compiler': shutil.which(os.environ.get('CXX') or ('cl' if os.name == 'nt' else 'c++')),
             'nvcc': shutil.which('nvcc'), 'scope': 'prerequisites_only_no_compilation_no_gpu_execution'}
    try:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME
    except (ImportError, OSError, RuntimeError) as error:
        facts['bootstrap_error'] = type(error).__name__ + ': ' + str(error)
    else:
        facts['torch'] = torch.__version__
        facts['torch_cuda'] = torch.version.cuda
        facts['cuda_home'] = CUDA_HOME
        if CUDA_HOME:
            executable = Path(CUDA_HOME) / 'bin' / ('nvcc.exe' if os.name == 'nt' else 'nvcc')
            if executable.is_file():
                facts['nvcc'] = str(executable)
    return facts


def ensure_native_toolchain(candidate: dict, runtime_path: Path, env: dict, output: Path) -> None:
    native = [name for name in candidate['files'] if Path(name).suffix.lower() in {'.cu', '.cpp', '.c', '.cuh'}]
    if not native:
        return
    runtime = json.loads(runtime_path.read_text(encoding='utf-8'))
    try:
        completed = subprocess.run([runtime['python'], '-X', 'utf8', '-B', str(Path(__file__)), '--runtime', str(runtime_path)],
                                   env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45)
        if completed.returncode:
            raise RuntimeError(completed.stderr[-2000:])
        facts = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
        facts = {'bootstrap_error': type(error).__name__ + ': ' + str(error)}
    missing = missing_tools(facts, any(Path(name).suffix.lower() in {'.cu', '.cuh'} for name in native))
    from .discovery import write_json
    write_json(output / 'native-toolchain.json', dict(facts, missing=missing, author_native_sources=native))
    if missing:
        raise NativeToolchainError('Native build toolchain unavailable: ' + '; '.join(missing) + '. See ' + str(output / 'native-toolchain.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(probe(json.loads(args.runtime.read_text(encoding='utf-8'))), ensure_ascii=False))
