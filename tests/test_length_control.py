"""Synthetic repeats of a frozen public archive; these are not new model calls."""
from copy import deepcopy
from itertools import product

import pytest

from eval import analyze_length_control as audit


def example():
    old = audit.review.read(audit.REFERENCE)['models']['qwen']
    count = old['costs']['cue']['prompt']
    q, r = divmod(count, 160)
    slots = [[q, q, q, 160-r]] + ([[q+1, q+1, q+1, r]] if r else [])
    hist = {}
    for token, n in old['patterns'].items():
        zh, en = token[5:9], token[13:17]
        hist[token + zh*2 + en*2] = n
    model = dict(patterns=hist, controls=old['controls'], template=old['template'],
                 costs={k: deepcopy(old['costs']['cue']) for k in audit.ARMS}, length_pairs=slots)
    return dict(study=audit.STUDY, registration=audit.REGISTRATION, queue=audit.QUEUE,
                prior=audit.PRIOR, codes=audit.earlier.CODES.copy(), models={'qwen': model})


def test_repeat_is_not_a_baseline_comparison():
    data = audit.replay(example())
    assert data['granite'] is None
    current, repeat = data['qwen']['current'], data['qwen']['repeat']
    assert set(current['arms']) == {'format', 'cue'} and current['joint_change'] == 0
    assert repeat['joint_pairs'] == {'both': 10, 'neither': 30}
    assert repeat['counts']['perfect']['old_base'] == 7
    assert repeat['counts']['perfect']['whole_story_range'] == [0, 0]
    assert all(t['cue_repeat_change'] == 0 for t in repeat['counts'].values())
    assert sum(t.get('corrected', 0) for t in repeat['by_target'].values()) == 0


def test_no_per_language_cherry_picking_or_invalid_routes():
    # Old cue passes zh only; new cue passes en only. Never two passes per story.
    row = 'L' + '00000011' + '00001100' + '11002011' + '11000011'
    out = audit.repeat_audit({row: 20})
    assert out['counts']['perfect']['whole_story_range'] == [20, 20]
    assert out['counts']['unresolved']['current_cue'] == 20
    assert out['counts']['miss']['current_cue'] == 0
    assert out['by_target']['prohibited']['unresolved'] == 20
    assert out['joint_pairs'] == {'loss': 20, 'gain': 20}


def test_replay_rejects_aggregate_only_match_or_wrong_archive():
    for fault in ('swap', 'frequency', 'bool', 'unknown', 'template', 'prefix', 'prior', 'cost'):
        obj = example()
        data = obj['models']['qwen']
        if fault == 'swap':
            # Keep the total identical, but break the length of two individual inputs.
            x, _, _, n = data['length_pairs'].pop(0)
            data['length_pairs'][:0] = [[x, x-1, x, 1], [x, x+1, x, 1], [x, x, x, n-2]]
        elif fault == 'frequency':
            data['length_pairs'][0][-1] -= 1
        elif fault == 'bool':
            data['length_pairs'][0][-1] = True
        elif fault == 'unknown':
            data['ids'] = []
        elif fault == 'template':
            data['template'] = '1'*64
        elif fault == 'prefix':
            hist = data['patterns']
            key = next(iter(hist))
            hist[key[0] + '2' + key[2:]] = hist.pop(key)
        elif fault == 'prior':
            obj['prior'] = '0'*64
        else:
            data['costs']['format']['prompt'] += 1
        with pytest.raises(ValueError):
            audit.replay(obj)


def test_every_direction_and_every_pair_of_binary_squares():
    for polarity, before, after in product('LE', product('01', repeat=4), product('01', repeat=4)):
        target = '0011' if polarity == 'L' else '1100'
        left, right = ''.join(before), ''.join(after)
        token = polarity + ('0000' + left)*2 + (left + right)*2
        report = audit.repeat_audit({token: 20})
        assert report['counts']['perfect']['cue_minus_format'] == 40*((right == target)-(left == target))
        for kind, bit in [('prohibited', '0'), ('allowed', '1')]:
            expected = sum(a != b and b == t == bit for a, b, t in zip(left, right, target))
            assert report['by_target'][kind].get('corrected', 0) == 40*expected
