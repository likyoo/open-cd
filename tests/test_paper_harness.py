"""Offline harness checks using real files and child processes, without model/GPU calls."""

import json
import sys
import tempfile
import time
from pathlib import Path

from minisweagent.exceptions import InterruptAgentFlow
from research_agent.paper_batch import run_jobs
from research_agent.paper_harness import apply_repair, checkpoint, guard_repetition, source_hashes, validate_checkpoint


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Unsafe operation accepted')


def test_checkpoint_and_core_protection():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        project = root / 'projects' / 'paper'
        project.mkdir(parents=True)
        (project / 'core.py').write_text('VALUE = 17\n', encoding='utf-8')
        (project / 'adapter.py').write_text('import old_package\nVALUE = 1\n', encoding='utf-8')
        attempt = root / 'attempt'
        attempt.mkdir()
        for name in ('source-study.json', 'source-excerpts.json'):
            (attempt / name).write_text('{}', encoding='utf-8')
        candidate = dict(directory='projects/paper', files=['core.py', 'adapter.py'],
                         verified_author_files={'core.py': 'author-receipt'},
                         integration_contract={'adapter_files': ['adapter.py'], 'adapter_hashes': {}})
        checkpoint(attempt, root, candidate, 'review_requested')
        assert validate_checkpoint(attempt, root)['stage'] == 'review_requested'
        before = source_hashes(root, candidate)
        rejects(lambda: apply_repair(root, candidate, {'reason': 'change core', 'changes': {'core.py': 'VALUE = 18\n'}}, attempt))
        rejects(lambda: apply_repair(root, candidate, {'reason': 'change semantics', 'changes':
                                                      {'adapter.py': 'import new_package\nVALUE = 2\n'}}, attempt))
        assert source_hashes(root, candidate) == before
        repaired = apply_repair(root, candidate, {'reason': 'fix import', 'changes':
                                                  {'adapter.py': 'import new_package\nVALUE = 1\n'}}, attempt)
        assert source_hashes(root, repaired)['core.py'] == before['core.py']
        assert repaired['integration_contract']['adapter_hashes']['adapter.py'] == source_hashes(root, repaired)['adapter.py']
        rejects(lambda: validate_checkpoint(attempt, root))
        checkpoint(attempt, root, repaired, 'repaired')
        assert validate_checkpoint(attempt, root)['candidate'] == repaired
        (attempt / 'source-study.json').write_text('{"changed": true}', encoding='utf-8')
        rejects(lambda: validate_checkpoint(attempt, root))


def test_progress_is_not_total_call_limit():
    with tempfile.TemporaryDirectory() as folder:
        class Environment:
            @guard_repetition(Path(folder) / 'progress.json')
            def execute(self, action):
                return {'output': str(action), 'returncode': 0}
        env = Environment()
        for index in range(50):
            env.execute({'read': index})
        for _ in range(5):
            env.execute({'read': 49})
        try:
            env.execute({'read': 49})
        except InterruptAgentFlow as error:
            assert error.messages[0]['extra']['exit_status'] == 'NoProgress'
        else:
            raise AssertionError('Repeated observations did not stop')


def test_batch_failure_stall_and_restart():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        worker = root / 'worker.py'
        worker.write_text('''import json, sys, time, subprocess
from pathlib import Path
p = Path(sys.argv[1])
job = json.loads(p.read_text())
if job['paper'] == 'fail':
    raise RuntimeError('deliberate offline fixture failure')
if job['paper'] == 'stall':
    child_code = "import time; from pathlib import Path; time.sleep(2); Path(" + repr(str(p.parent / 'orphan.txt')) + ").write_text('orphan')"
    subprocess.Popen([sys.executable, '-B', '-c', child_code])
    time.sleep(30)
(p.parent / 'result.json').write_text(json.dumps({'status': 'awaiting_collection_review'}))
''', encoding='utf-8')
        jobs = [{'paper': name, 'idle_timeout_seconds': 1} for name in ('fail', 'stall', 'pass')]
        first = run_jobs(jobs, root, [sys.executable, '-B', str(worker)])
        assert [r['result']['status'] for r in first] == ['failed', 'failed', 'awaiting_collection_review']
        assert 'no observable progress' in first[1]['result']['reason']
        time.sleep(2)
        assert not (root / '0002' / 'orphan.txt').exists(), 'Worker descendant survived timeout'
        receipts = [(root / f'{i:04d}' / 'result.json').stat().st_mtime_ns for i in range(1, 4)]
        assert run_jobs(jobs, root, [sys.executable, '-B', str(worker)]) == first
        assert receipts == [(root / f'{i:04d}' / 'result.json').stat().st_mtime_ns for i in range(1, 4)]


if __name__ == '__main__':
    test_checkpoint_and_core_protection()
    test_progress_is_not_total_call_limit()
    test_batch_failure_stall_and_restart()
    print('PASS checkpoint provenance, core protection, restricted repair, progress and real-process batch isolation; no GPU/model calls')
