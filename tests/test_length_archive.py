"""The failed handoff remains failed, even though one full record was recoverable."""
from hashlib import sha256
from itertools import product
from pathlib import Path

import pytest

from eval import length_recovery as audit

FILE = Path(__file__).resolve().parents[1] / 'docs/results/length_control_counts.json'


def test_descriptive_only_and_repeated_prompt():
    assert sha256(FILE.read_bytes()).hexdigest() == '019e90770dd7859f69692d444491028b8febf7ba35a219f5ab8b78c034cbb6ee'
    out = audit.replay(audit.review.read(FILE))
    assert out['primary'] is None and out['status']['accepted'] == []
    assert out['status']['qwen'] == 'recovered_descriptive_only'
    assert out['status']['granite'] == 'not_started' and out['descriptive']['granite'] is None
    data = out['descriptive']['qwen']
    assert data['equal_length_pairs'] == 160
    now = data['current']
    assert now['joint_pairs'] == {'both': 3, 'gain': 7, 'loss': 1, 'neither': 29}
    assert now['family_half_units'] == [0, 1, 13, 5, 1]
    assert now['omit_one'] == [4/38, 7/38]
    assert now['joint_change'] == 6/40
    assert all(cost['prompt'] == 70538 for cost in now['costs'].values())
    for stats in data['repeat']['by_language'].values():
        assert stats['both_correct'] + stats['both_wrong'] == 80
    assert out['correctness_bfc']['all'] == {'prohibited': {'000': 10, '001': 6, '010': 1, '011': 1, '100': 4, '101': 6, '110': 2, '111': 50}, 'allowed': {'000': 17, '001': 7, '010': 2, '011': 4, '100': 1, '110': 1, '111': 48}, 'square': {'000': 28, '001': 4, '010': 1, '100': 1, '101': 3, '111': 3}}
    fields = ('joint_correct', 'correct', 'false_external', 'false_local', 'invalid')
    assert [tuple(now['languages'][lang][arm][k] for k in fields)
            for lang, arm in product(('zh', 'en'), ('format', 'cue'))] == [
        (4, 57, 15, 8, 0), (8, 66, 6, 8, 0), (0, 52, 11, 17, 0), (2, 56, 11, 13, 0)]


@pytest.mark.parametrize('fault', ['promotion', 'missing', 'length', 'repeat', 'extra'])
def test_cannot_promote_or_replace_recovered_results(fault):
    obj = audit.review.read(FILE)
    stage = obj['packet']['models']['qwen']
    if fault == 'promotion':
        obj['status']['accepted'].append('qwen')
    elif fault == 'missing':
        del obj['status']
    elif fault == 'length':
        stage['length_pairs'][0][1] += 1
    elif fault == 'repeat':
        stage['patterns'].popitem()
    else:
        obj['reason'] = 'unexpected'
    with pytest.raises(ValueError):
        audit.replay(obj)


def test_every_correctness_triple_in_both_directions():
    for first, flags in product('LE', product('01', repeat=3)):
        good, bad = ('0011', '1100') if first == 'L' else ('1100', '0011')
        base, fmt, cue = [good if x == '1' else bad for x in flags]
        sig = first + (base + cue)*2 + (fmt + cue)*2
        tri = audit.correctness_triples({sig: 1})
        for lang in ('zh', 'en'):
            assert tri[lang]['square'] == {''.join(flags): 1}
            assert tri[lang]['prohibited'] == tri[lang]['allowed'] == {''.join(flags): 2}
        for value in (bad if cue == good else good, '2001'):
            with pytest.raises(ValueError):
                audit.correctness_triples({sig[:-4] + value: 1})
