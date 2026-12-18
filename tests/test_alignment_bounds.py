"""Independent small-panel oracles: no GPU or input texts."""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
from pathlib import Path

import pytest

from eval import alignment_bounds as b


def test_all_histograms_through_four_squares():
    # Retain the actual labeled 2x2 tables instead of computing diagonal counts.
    for n in range(1, 5):
        feasible = defaultdict(set)
        intervals = defaultdict(set)
        for sample in combinations_with_replacement(b.CODES, n):
            key = tuple(tuple(sorted(x[i] + x[j] for x in sample))
                        for i, j in ((0, 1), (0, 2), (1, 3), (2, 3)))
            feasible[key].add(sample.count('1111'))
            outcome = b.identify(Counter(sample))
            assert outcome['triples'] == [outcome['actual']]*2
            intervals[key].add(tuple(outcome['edges']))
        for key, support in feasible.items():
            assert intervals[key] == {(min(support), max(support))}


def test_all_triples_can_agree_with_different_joint_counts():
    even, odd = [{x: 1 for x in b.CODES if x.count('1') % 2 == p} for p in (0, 1)]
    for i in range(4):
        def margin(h):
            return Counter(x[:i]+x[i+1:] for x in h)
        assert margin(even) == margin(odd)
    assert [b.identify(t)['actual'] for t in [even, odd]] == [1, 0]
    assert b.identify(even)['triples'] == b.identify(odd)['triples'] == [0, 1]
    assert b.identify({x: 2 for x in b.CODES})['triples'] == [0, 4]


def test_diagonal_incompatibility_and_strict_counts():
    with pytest.raises(ValueError, match='incompatible diagonal'):
        b.edge_bounds(2, [1]*4, [1, 1, 1, 0])
    for n in (True, -1, 2.0, '2'):
        with pytest.raises(ValueError):
            b.edge_bounds(n, [0]*4, [0]*4)
    with pytest.raises(ValueError, match='edge table'):
        b.edge_bounds(3, [1]*4, [1, 1, 1, 2])
    for hist in ({}, {'1111': True}, {'1102': 1}, {'0110': -1}):
        with pytest.raises(ValueError):
            b.identify(hist)


def test_unresolved_errors_are_not_routes():
    rows = [('L', '0011'), ('E', '1100'), ('E', '1120'), ('L', '0081')]
    assert b.joint_bounds(rows)['actual'] == 2
    with pytest.raises(ValueError):
        b.joint_bounds([('E', '1190')])
    with pytest.raises(ValueError):
        b.summarize({'one': []})


def test_old_matched_panels_from_public_predictions():
    packet = b.panel.review.read(Path(__file__).resolve().parents[1] / 'docs/results/transfer_counts.json')
    report = b.matched(packet)
    assert [report[m][v]['actual'] for m in ('qwen', 'granite') for v in ('prose', 'record')] == [2, 0, 0, 1]
