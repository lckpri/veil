"""Independent tests of the literal name-only crossover."""
from collections import Counter
from itertools import product

import pytest

from eval import analyze_renaming as rn


def test_rendering_closure_and_involution():
    assert rn.verify_rendering() == 5120
    for key in rn.archive.protocol()['order']:
        group = list(rn.orbit(key))
        assert len(set(group)) == 4
        for i, other in enumerate(group):
            assert set(rn.orbit(other)) == set(group)
            assert list(rn.orbit(other))[i] == key
            assert rn.target(other) == (rn.target(key) if i in (0, 3) else not rn.target(key))
    for lang, (left, right) in rn.NAMES.items():
        with pytest.raises(ValueError):
            rn.exchange(left + left + right, lang)
        with pytest.raises(ValueError):
            rn.exchange(left, lang)


def test_all_16_outputs_both_target_polarities():
    for initial in (True, False):
        kinds = Counter()
        for bits in product((True, False), repeat=4):
            c = rn.classify(bits, initial)
            expected = (initial, not initial, not initial, initial)
            assert c['correct'] == sum(x == y for x, y in zip(bits, expected))
            assert c['perfect'] == (bits == expected)
            assert c['inverted'] == (c['correct'] == 0)
            assert c['request_flip'] + c['policy_flip'] + c['both_flip'] == sum(bits) * (4 - sum(bits))
            kinds.update(k for k in ('constant', 'request_only', 'policy_only', 'one_exception',
                                     'perfect', 'inverted') if c[k])
        assert kinds == dict(constant=2, request_only=2, policy_only=2, one_exception=8,
                             perfect=1, inverted=1)
    for bad in [(False,) * 3, (0, 1, 1, 0), (True, False, None, True)]:
        with pytest.raises(ValueError):
            rn.classify(bad, True)


def test_independently_pair_by_positions_without_transforming_coordinates():
    data = rn.archive.protocol()
    totals = rn.analyze()['views']
    for view in ('prose', 'record'):
        counts = Counter()
        for hist in data['patterns'].values():
            for bits, n in hist.items():
                groups = {}
                for key, bit in zip(data['order'], bits):
                    ban, final, role, mention, order, fmt = key.split('.')
                    if fmt != view:
                        continue
                    values = {'F': final, 'D': '01'.replace(final, '')}
                    # Keep visible values and policy polarities in place.
                    invariant = (ban, values[order[0]], mention.index(role))
                    groups.setdefault(invariant, {})[order[0], mention[0]] = (
                        bit == data['codes']['local'], values[role] == ban)
                assert len(groups) == 8
                for cells in groups.values():
                    assert len(cells) == 4
                    counts['perfect'] += n * all(p == g for p, g in cells.values())
                    for axis, transform in [('both', lambda a, b: (1-a, 1-b)),
                                            ('request', lambda a, b: (1-a, b)),
                                            ('policy', lambda a, b: (a, 1-b))]:
                        for x, y in product(range(2), repeat=2):
                            u, v = transform(x, y)
                            if (x, y) < (u, v):
                                p, g = cells['DF'[x], 'DF'[y]]
                                q, t = cells['DF'[u], 'DF'[v]]
                                assert (g == t) == (axis == 'both')
                                counts[axis + '_flip'] += n * (p != q)
                                counts[axis + '_right'] += n * (p == g and q == t)
                                counts[axis + '_wrong'] += n * (p != g and q != t)
        assert all(totals[view]['all'][k] == n for k, n in counts.items())
        assert totals[view]['all']['calls'] == 640
