"""Offline provenance audit for explicitly grouped paper attempts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .discovery import write_json
from .open_checks import require_closed_checks


GROUPS = {'A': 'known_with_delivery_reuse', 'B': 'known_without_delivery_reuse',
          'C': 'unseen_with_general_experience', 'D': 'unseen_isolated_history'}


def summarize(manifest: list[dict]) -> dict:
    rows = []
    seen = set()
    for entry in manifest:
        group = entry['group']
        if group not in GROUPS or not entry.get('paper'):
            raise ValueError('Each evaluation entry requires group A/B/C/D and paper')
        run = Path(entry['attempt']).resolve()
        if run in seen:
            raise ValueError('An attempt cannot be counted twice')
        seen.add(run)
        path = run / 'workflow.json'
        if not path.is_file():
            rows.append(entry | {'observation': 'not_run'})
            continue
        state = json.loads(path.read_text(encoding='utf-8'))
        selected = json.loads((run / 'selected.json').read_text(encoding='utf-8'))
        paper = selected['paper']
        if entry['paper'] != paper['paper_id'] + 'v' + str(paper['version']):
            raise ValueError('Evaluation paper differs from the recorded attempt')
        reuse = {key: bool(state.get(key)) for key in ('reused_from', 'source_study_from', 'candidate_from')}
        row = entry | {'observation': state['status'], 'reuse': reuse,
                       'history_policy_violation': (group == 'B' and reuse['reused_from']) or (group == 'D' and any(reuse.values())),
                       'asset_cache_isolation': 'not_measured', 'acceptance': 'not_verified'}
        delivery = run / 'delivery.json'
        if delivery.is_file():
            proof = json.loads(delivery.read_text(encoding='utf-8'))
            try:
                require_closed_checks(run, proof['source_hashes'], proof.get('source_study_sha256'))
            except (ValueError, OSError, KeyError, TypeError) as error:
                row['check_gate'] = 'blocked'
                row['check_gate_reason'] = str(error)
            else:
                row['check_gate'] = 'passed'
        rows.append(row)
    return {'scope': 'observed_status_and_provenance_only_not_acceptance_or_generalization_proof',
            'groups': {group: {'description': label,
                              'observations': dict(Counter(row['observation'] for row in rows if row['group'] == group)),
                              'history_policy_violations': sum(bool(row.get('history_policy_violation')) for row in rows if row['group'] == group)}
                       for group, label in GROUPS.items()}, 'rows': rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(json.loads(args.manifest.read_text(encoding='utf-8'))))


if __name__ == '__main__':
    main()
