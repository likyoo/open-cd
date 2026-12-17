import pytest

from research_agent.official_assets import MissingEvidence, validate_official_proposal


def fixture():
    quote = 'published source evidence for protocol'
    sources = {'README.md': quote}
    spec = dict(supported=True, asset_index=0, input_mode='pair', mean=[.4]*6, std=[.2]*6,
                channels=1, output_kind='probabilities', output_index=None, constructor_kwargs={},
                strip_prefix='', state_dict_key=None, changed_logit_bias=0,
                evidence={key: {'path': 'README.md', 'quote': quote}
                          for key in ('checkpoint', 'constructor', 'normalization', 'prediction')})
    return spec, {'pair_binding': {'channels': 1, 'output_kind': 'probabilities', 'output_index': None, 'constructor_kwargs': {}}}, sources


def test_three_channel_protocol_cannot_reach_asset_download_or_gpu():
    spec, candidate, sources = fixture()
    with pytest.raises(ValueError, match='Invalid mean'):
        validate_official_proposal(spec | {'mean': [.4]*3}, candidate, sources, [{}])
    with pytest.raises(ValueError, match='Unsupported normalization'):
        validate_official_proposal(spec | {'std': [0]*6}, candidate, sources, [{}])
    assert validate_official_proposal(spec, candidate, sources, [{}])['mean'] == [.4]*6
    with pytest.raises(MissingEvidence, match='channels'):
        validate_official_proposal(spec | {'channels': 2, 'output_kind': 'logits'}, candidate, sources, [{}])


def test_validated_training_protocol_is_reused_without_losing_target_rules():
    spec, candidate, sources = fixture()
    source = 'import torch\ndef composite_loss(x,y):\n    return (x-y).square().mean()\n'
    sources['loss.py'] = source
    sources['train.py'] = 'labels = labels.float().unsqueeze(1)\nloss = composite_loss(pred, labels)'
    loss = dict(kind='author_function', path='loss.py', name='composite_loss', output_indices=None,
                output_weights=[1.0], label_resize_mode=None, target_layout='N1HW', target_dtype='float',
                evidence={'path':'train.py','quote':'loss = composite_loss(pred, labels)'},
                target_evidence={'path':'train.py','quote':'labels = labels.float().unsqueeze(1)'})
    candidate['pair_binding']['training_loss'] = loss
    result = validate_official_proposal(spec | {'training_loss': {'kind': 'author_function', 'name': 'composite_loss'}}, candidate, sources, [{}])
    assert result['training_loss'] == loss and result['training_loss_origin'] == 'validated_pair_binding'
    with pytest.raises(MissingEvidence, match='contradicts'):
        validate_official_proposal(spec | {'training_loss': {'kind': 'cross_entropy'}}, candidate, sources, [{}])
