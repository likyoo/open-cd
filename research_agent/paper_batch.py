"""Sequential batch execution with per-paper process isolation and durable receipts."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import typer

from .discovery import write_json
from .paper_harness import fingerprint
from .workspace import task_lock
from .workspace_cli import configuration


def windows_job(pid: int):
    """Keep worker descendants in a kernel job released on timeout or supervisor exit."""
    import ctypes
    from ctypes import wintypes

    class Limits(ctypes.Structure):
        _fields_ = [('process_time', ctypes.c_int64), ('job_time', ctypes.c_int64),
                    ('flags', wintypes.DWORD), ('min_working_set', ctypes.c_size_t),
                    ('max_working_set', ctypes.c_size_t), ('active_processes', wintypes.DWORD),
                    ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in ('reads', 'writes', 'other', 'read_bytes', 'write_bytes', 'other_bytes')]

    class Extended(ctypes.Structure):
        _fields_ = [('basic', Limits), ('io', IO), ('process_memory', ctypes.c_size_t),
                    ('job_memory', ctypes.c_size_t), ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    process = None
    try:
        info = Extended()
        info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not handle or not kernel.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        process = kernel.OpenProcess(0x0101, False, pid)
        if not process or not kernel.AssignProcessToJobObject(handle, process):
            raise ctypes.WinError(ctypes.get_last_error())
    except OSError:
        if handle:
            kernel.CloseHandle(handle)
        raise
    finally:
        if process:
            kernel.CloseHandle(process)
    return lambda: kernel.CloseHandle(handle)


def run_process(command: list[str], log, roots: list[Path], idle_timeout: float) -> tuple[int, bool]:
    """Watch activity, not total runtime; terminate only this worker's process tree."""
    def activity():
        found = []
        for root in roots:
            for p in sorted(root.rglob('*')) if root.exists() else []:
                if p.suffix not in {'.json', '.log', '.jsonl'}:
                    continue
                try:
                    stat = p.stat()
                except FileNotFoundError:
                    continue
                found.append((str(p), stat.st_size, stat.st_mtime_ns))
        return found

    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=os.name != 'nt',
                          creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0) as child:
        try:
            close_job = windows_job(child.pid) if os.name == 'nt' else None
        except OSError:
            child.kill()
            child.wait()
            raise
        try:
            previous, last_progress = activity(), time.monotonic()
            while child.poll() is None:
                current = activity()
                if current != previous:
                    previous, last_progress = current, time.monotonic()
                if idle_timeout > 0 and time.monotonic() - last_progress >= idle_timeout:
                    if close_job:
                        close_job()
                        close_job = None
                    else:
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    return child.returncode, True
                time.sleep(min(2, max(0.01, idle_timeout / 4)) if idle_timeout > 0 else 2)
            return child.returncode, False
        finally:
            if close_job:
                close_job()
            elif child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run_jobs(jobs: list[dict], output: Path, command: list[str], *, retry_failed: bool = False) -> list[dict]:
    """Run independent jobs; exceptions and nonzero exits never cancel following jobs."""
    results = []
    for index, job in enumerate(jobs, 1):
        folder = output / f'{index:04d}'
        folder.mkdir(exist_ok=True)
        path = folder / 'job.json'
        if path.is_file() and json.loads(path.read_text(encoding='utf-8')) != job:
            raise ValueError('Batch job inputs changed')
        write_json(path, job)
        receipt = folder / 'result.json'
        if receipt.is_file() and retry_failed:
            previous = json.loads(receipt.read_text(encoding='utf-8'))
            if previous.get('status') in {'failed', 'validation_failed', 'validation_blocked'}:
                from uuid import uuid4
                receipt.rename(folder / f'result-prior-{uuid4().hex}.json')
        if not receipt.is_file():
            write_json(folder / 'state.json', {'status': 'running'})
            try:
                with (folder / 'worker.log').open('a', encoding='utf-8') as log:
                    code, stalled = run_process(command + [str(path)], log,
                                                [folder] + [Path(p) for p in job.get('activity_roots', [])],
                                                job.get('idle_timeout_seconds', 1800))
            except OSError as error:
                code, stalled = -1, False
                write_json(receipt, {'status': 'failed', 'reason': str(error), 'error_type': type(error).__name__})
            if stalled or not receipt.is_file():
                write_json(receipt, {'status': 'failed', 'exit_code': code,
                                     'reason': 'Worker made no observable progress; checkpoint retained' if stalled
                                     else 'Worker exited without a result; inspect worker.log'})
        result = json.loads(receipt.read_text(encoding='utf-8'))
        results.append({'paper': job['paper'], 'job': str(path), 'result': result})
        write_json(folder / 'state.json', {'status': 'finished', 'result_status': result['status']})
        write_json(output / 'summary.json', {'completed': len(results), 'total': len(jobs), 'results': results})
    return results


def batch(papers: Path = typer.Argument(..., exists=True), output: Path = typer.Option(...),
          config: Optional[Path] = typer.Option(None),
          retry_failed: bool = typer.Option(False, "--retry-failed")) -> None:
    """Run a JSON list of versioned arXiv IDs; retain results and never collect automatically."""
    from .arxiv import normalize_id

    cfg = configuration(config)
    cfg.validate()
    selected = json.loads(papers.read_text(encoding='utf-8'))
    if not isinstance(selected, list) or not selected or not all(isinstance(p, str) for p in selected):
        raise typer.BadParameter('papers must be a nonempty JSON list of versioned arXiv IDs')
    normalized = [normalize_id(p) for p in selected]
    if any(not re.search(r'v[1-9]\d*(?:\.pdf)?$', p.strip()) for p in selected) or len(set(normalized)) != len(normalized):
        raise typer.BadParameter('Use distinct, explicitly versioned papers')
    output = output.resolve()
    if not output.is_relative_to(cfg.artifact_root.resolve()) or output == cfg.artifact_root.resolve():
        raise typer.BadParameter('Batch output must be a subdirectory of artifact_root')
    output.mkdir(parents=True, exist_ok=True)
    options = (config or Path(__file__).with_name('workspace_config.local.json')).resolve(strict=True)
    settings_hash = fingerprint(json.loads(options.read_text(encoding='utf-8')))
    settings = json.loads(options.read_text(encoding='utf-8'))
    jobs = [dict(paper=f'{number}v{version}', config=str(options), settings_hash=settings_hash,
                 variant=f'batch-{fingerprint(str(output))[:8]}-{index}',
                 idle_timeout_seconds=settings.get('harness', {}).get('idle_timeout_seconds', 1800))
            for index, (number, version) in enumerate(normalized, 1)]
    from .workspace import task_identity
    for job in jobs:
        job['activity_roots'] = [str(cfg.artifact_root / task_identity(job['paper'], job['variant'])[1])]
    manifest = output / 'batch.json'
    definition = {'jobs': jobs, 'policy': 'engineering-v2-no-auto-collection'}
    with task_lock(cfg, 'local-gpu-validation'), task_lock(cfg, 'batch-' + fingerprint(str(output))[:16]):
        if manifest.is_file() and json.loads(manifest.read_text(encoding='utf-8')) != definition:
            raise ValueError('Batch manifest/config changed; use a new output directory')
        write_json(manifest, definition)
        results = run_jobs(jobs, output, [sys.executable, '-X', 'utf8', '-B', '-m', 'research_agent.paper_batch'], retry_failed=retry_failed)
    typer.echo(json.dumps({'summary': str(output / 'summary.json'), 'completed': len(results)}, ensure_ascii=False))


def worker(path: Path) -> None:
    from .paper_workflow import run

    job = json.loads(path.read_text(encoding='utf-8'))
    try:
        options = Path(job['config'])
        settings = json.loads(options.read_text(encoding='utf-8'))
        if fingerprint(settings) != job['settings_hash']:
            raise ValueError('Worker configuration changed')
        result = run(job['paper'], configuration(options), Path(__file__).resolve().parents[1] / 'research_records',
                     None, job['variant'], settings.get('experiment', {}), ui=None)
    except Exception as error:
        result = {'status': 'failed', 'reason': str(error), 'error_type': type(error).__name__}
    write_json(path.parent / 'result.json', result)


if __name__ == '__main__':
    worker(Path(sys.argv[1]))
