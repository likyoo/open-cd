"""Offline historical-delivery validation; no network, model calls or GPU."""
import json
import tempfile
from pathlib import Path

from research_agent import official_runner, pair_adapter
from research_agent.paper_experiment import ACCEPTANCE_STANDARD, digest
from research_agent.paper_reuse import validate_delivery


def rejects(call):
    try:
        call()
    except (ValueError, KeyError, OSError):
        return
    raise AssertionError('Stale evidence accepted')


def test_model_delivery_reuse_rejects_stale_evidence():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        checkout = root / 'checkout'
        project = checkout / 'projects' / 'model'
        project.mkdir(parents=True)
        (project / 'model.py').write_text('VALUE = 1\n', encoding='utf-8')
        run = root / 'attempt'
        run.mkdir()
        entry = root / 'experiment.py'
        verifier = root / 'verify_model_training.py'
        entry.write_text('entry', encoding='utf-8')
        verifier.write_text('verifier', encoding='utf-8')
        for name in ('candidate.patch', 'manifest.json', 'parity.json'):
            (run / name).write_text('{}', encoding='utf-8')
        hashes = {'model.py': digest(project / 'model.py')}
        counts = {'train': 7120, 'val': 1024, 'test': 2048}
        evidence = dict(passed=True, initialization='official_checkpoint', candidate_source_hashes=hashes,
                        updates=128, manifest_sha256=digest(run / 'manifest.json'), dataset_counts=counts,
                        checks=['author_loss_gradient_update_parity', 'full_dataset_configuration',
                                'native_train_validate', 'optimizer_resume_64_to_128',
                                'changed_checkpoint_weights', 'new_process_full_test'],
                        actions=[dict(action=a, state='succeeded', result=v) for a, v in
                                 [('check', {'dataset_counts': counts}), ('train', {'iteration': 64}),
                                  ('resume', {'iteration': 128}), ('test', {})]])
        (run / 'training.json').write_text(json.dumps(evidence), encoding='utf-8')
        report = dict(acceptance_standard=ACCEPTANCE_STANDARD, engineering_validation='passed',
                      source_hashes=hashes, runner_sha256=digest(entry), method_type='model_or_module',
                      evaluation_mode='official_checkpoint_and_training_function',
                      author_checkpoint_equivalence='passed', training_function_validation='passed',
                      training_verifier_sha256=digest(verifier),
                      official_runner_sha256=digest(Path(official_runner.__file__)))
        for key, name in [('training_function_report', 'training.json'),
                          ('official_manifest', 'manifest.json'), ('author_checkpoint_report', 'parity.json')]:
            report[key] = str(run / name)
            report[key + '_sha256'] = digest(run / name)
        path = run / 'experiment-report.json'
        def save(value):
            path.write_text(json.dumps(value), encoding='utf-8')
        save(report)
        result = dict(source_hashes=hashes, patch=str(run / 'candidate.patch'),
                      patch_sha256=digest(run / 'candidate.patch'), experiment_report=str(path),
                      author_checkpoint_report=report['author_checkpoint_report'])
        candidate = dict(directory='projects/model', pair_binding={'key': 'model.py@Model'},
                         adapter_digest=digest(Path(pair_adapter.__file__)))
        check = lambda: validate_delivery(run, result, candidate, checkout, {'entry': str(entry)})
        assert check() == report
        for field in ('runner_sha256', 'training_verifier_sha256', 'official_runner_sha256',
                      'training_function_report_sha256', 'official_manifest_sha256',
                      'author_checkpoint_report_sha256'):
            save(report | {field: 'stale'})
            rejects(check)
        save(report | {'training_function_validation': 'pending'})
        rejects(check)
        save(report)
        candidate['adapter_digest'] = 'old-generator'
        rejects(check)
        candidate['adapter_digest'] = digest(Path(pair_adapter.__file__))
        (project / 'model.py').write_text('VALUE = 2\n', encoding='utf-8')
        rejects(check)
        (project / 'model.py').write_text('VALUE = 1\n', encoding='utf-8')
        assert check() == report
        outside = root / 'outside.json'
        outside.write_text((run / 'training.json').read_text(encoding='utf-8'), encoding='utf-8')
        save(report | {'training_function_report': str(outside)})
        rejects(check)


if __name__ == '__main__':
    test_model_delivery_reuse_rejects_stale_evidence()
    print('PASS shared delivery reuse: valid receipt, stale tools, tampered reports, source and provenance; no GPU')
