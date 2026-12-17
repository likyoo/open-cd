"""Normalize static review routing without promoting runtime questions to code defects."""

import hashlib
import re


def normalize_review(result: dict, previous: dict | None = None) -> dict:
    if 'issues' not in result:
        return result
    issues = result['issues']
    if not isinstance(issues, list) or len(issues) > 32:
        raise ValueError('Review issues must be a bounded list')
    categories = {'source_mismatch','runtime_check','resource_gap','limitation'}
    normalize = lambda value: re.sub(r'\s+',' ',value.strip().lower())
    old = {(i.get('category'),normalize(i.get('description',''))):i.get('id') for i in (previous or {}).get('issues',[])}
    ids = set()
    for issue in issues:
        if not isinstance(issue,dict) or issue.get('category') not in categories or not isinstance(issue.get('description'),str) or not issue['description'].strip():
            raise ValueError('Each review issue needs a recognized category and concrete description')
        key = (issue['category'],normalize(issue['description']))
        issue['id'] = old.get(key) or issue.get('id') or hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        if not isinstance(issue['id'],str) or not issue['id'].strip() or issue['id'] in ids:
            raise ValueError('Review issue IDs must be unique nonempty strings')
        ids.add(issue['id'])
    active = {issue['category'] for issue in issues}
    if active:
        result = dict(result,decision='repair' if active & {'source_mismatch','resource_gap'} else 'validate')
    return result
