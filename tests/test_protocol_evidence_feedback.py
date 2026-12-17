import json

import pytest

from research_agent.pair_protocol import correction_feedback, validate_choice
from research_agent.paper_training import exact_evidence


def test_separate_target_fragments_preserve_exact_source_requirement():
    sources = {'train.py': 'gts = gts.cuda().float()\nrun_network()\ngts = torch.unsqueeze(gts, dim=1)\n'}
    refs = [{'path': 'train.py', 'quote': 'gts = gts.cuda().float()'},
            {'path': 'train.py', 'quote': 'gts = torch.unsqueeze(gts, dim=1)'}]
    assert exact_evidence(refs, sources, 'training_loss.target_evidence', allow_multiple=True) == refs
    with pytest.raises(ValueError, match='contiguous'):
        exact_evidence({'path': 'train.py', 'quote': 'gts = gts.cuda().float()\n...\ngts = torch.unsqueeze(gts, dim=1)'}, sources, 'target_evidence')
    for bad in (None, {}, [], [{'path': 'train.py', 'quote': None}]):
        with pytest.raises(ValueError):
            exact_evidence(bad, sources, 'target_evidence', allow_multiple=True)


def test_feedback_supplies_real_source_without_stitching_missing_lines():
    source = 'gts = gts.cuda().float()\n# actual trainer\npred = model(x)\ngts = torch.unsqueeze(gts, dim=1)\nloss = criterion(pred, gts)\n'
    choice = {'training_loss': {'path': 'loss.py', 'target_evidence': {'path': 'train.py', 'quote': 'invented ...'}}}
    feedback = correction_feedback(ValueError('training_loss.target_evidence[0].quote mismatch'), choice,
                                   {'train.py': source, 'loss.py': 'def criterion(x,y): return x-y'})
    refs = json.loads(feedback.split('\n', 1)[1])
    assert refs and all(ref['source_excerpt'] in {'train.py': source, 'loss.py': 'def criterion(x,y): return x-y'}[ref['path']] for ref in refs)
    assert 'gts = gts.cuda().float()' in feedback and 'training_loss.target_evidence' in feedback
