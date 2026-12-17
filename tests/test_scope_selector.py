"""Independent enumeration for historical role-selection sensitivity."""
from collections import Counter
from itertools import combinations, product

import pytest

from eval import analyze_selector as sel


def test_closed_reader_and_failure_modes():
    n, answers = sel.inventory()
    assert n == 160 and len(answers) == 8 and all(k[1] == v for k, v in answers.items())
    a = '草稿的安排适用以下规则。'
    b = '终稿的安排不适用以下规则。'
    assert sel.directive_role(a + '\n' + b) == sel.directive_role(b + '\n' + a) == 'D'
    for bad in (None, '', a, a + '\n' + a, b + '\n' + b, a + '\n' + b + '\n例外',
                a + '\n' + b.replace('不适用', '适用'), 'unknown\n' + b):
        assert sel.directive_role(bad) is None
    with pytest.raises(ValueError):
        sel.evaluate(sel.units(), 'record', lambda k: None)


def test_published_totals_and_reference_control():
    report = sel.analyze()
    for view, prior in [('prose', [(100, 35), (79, 47), (62, 21), (117, 61)]),
                        ('record', [(37, 92), (73, 70), (15, 40), (95, 122)])]:
        fixed = report['views'][view]['fixed']
        assert fixed['directive_reader'] == fixed['governed_first']
        assert [tuple(fixed[k][e] for e in sel.ERRORS)
                for k in ('DF', 'FD', 'governed_first', 'governed_last')] == prior
        for name in ('DF', 'FD', 'mentioned_first', 'mentioned_last'):
            assert fixed[name]['wrong_role'] == 80
        for e in sel.ERRORS:
            total = fixed['DF'][e] + fixed['FD'][e]
            assert total == fixed['mentioned_first'][e] + fixed['mentioned_last'][e]
            assert total == fixed['governed_first'][e] + fixed['governed_last'][e]


def test_fixed_size_bounds_by_enumeration():
    for deltas in ([0], [-1, 1, 0, 0, 1], [-9, 2, 2, 3, -4, 1]):
        for n in range(len(deltas)+1):
            values = list(map(sum, combinations(deltas, n)))
            assert sel.bounds(deltas, n) == [min(values), max(values)]
    for n in (True, -1, 3):
        with pytest.raises(ValueError):
            sel.bounds([1, 2], n)


def test_directive_ranges_from_all_256_functions():
    report = sel.analyze()['views']
    # Independently project the public archive for each language/scope/order,
    # summing over the assignment, ban, task type and anonymous patterns.
    data = sel.archive.protocol()
    for view in sel.VIEWS:
        costs = Counter()
        for group, patterns in data['patterns'].items():
            lang = group.split('.')[0]
            for bits, count in patterns.items():
                for key, code in zip(data['order'], bits):
                    ban, final, role, mention, order, fmt = key.split('.')
                    if fmt != view:
                        continue
                    label = (ban == final) == (role == 'F')
                    if (code == data['codes']['local']) != label:
                        costs[(lang, role, mention), order[0], int(not label)] += count
        keys = list(product(('zh', 'en'), 'DF', ('DF', 'FD')))
        values = [[] for _ in range(9)]
        for predicted in product('DF', repeat=8):
            picks = list(zip(keys, predicted))
            k = sum(k[1] != v for k, v in picks)
            values[k].append([sum(costs[key, first, j] for key, first in picks) for j in (0, 1)])
        block = report[view]['directive']
        for i, error in enumerate(sel.ERRORS):
            for k, pairs in enumerate(values):
                vals = [p[i] for p in pairs]
                assert block['marginal_ranges'][error][k] == [min(vals), max(vals)]
        first = next(k for k, pairs in enumerate(values) if any(
            fe >= block['targets']['false_external'] or fl >= block['targets']['false_local']
            for fe, fl in pairs))
        assert first == block['first_possible_tie_or_loss']
        assert block['max_guaranteed_wrong_units'] == first - 1


def test_one_policy_cost_bounds_use_assignment_pair_not_single_calls():
    report = sel.analyze()['views']
    for v, loss in [('prose', 14), ('record', 22)]:
        block = report[v]['policy']
        assert block['units'] == 160 and block['policies_per_unit'] == 1
        assert block['first_possible_tie_or_loss'] == loss
        assert block['max_guaranteed_wrong_units'] == loss-1
        for e in sel.ERRORS:
            lo, hi = [report[v]['fixed'][k][e] for k in ('governed_first', 'governed_last')]
            for k, (a, b) in enumerate(block['marginal_ranges'][e]):
                assert a <= lo*(160-k)/160 + hi*k/160 + 1e-10
                assert b + 1e-10 >= (lo*(160-k) + hi*k)/160
                assert 0 <= a <= b <= 160


def test_joint_success_uses_one_selector_for_every_metric_and_view():
    from math import comb
    report = sel.analyze()
    rows = sel.units()
    keys = sorted({key for key, _ in rows})
    # Sum four-dimensional changes from a perfect reader instead of replaying
    # predictors. The same subset of directives is wrong in both views.
    changes = {k: Counter() for k in keys}
    for key, observed in rows:
        right, wrong = key[1], 'DF'.replace(key[1], '')
        for view in sel.VIEWS:
            for i, error in enumerate(sel.ERRORS):
                changes[key][view, error] += observed[view, wrong][i] - observed[view, right][i]
    assert sum(b['selectors'] for b in report['joint']) == 256
    for k, bucket in enumerate(report['joint']):
        assert bucket['wrong_directives'] == k and bucket['selectors'] == comb(8, k)
        passed = Counter()
        for subset in combinations(keys, k):
            wins = []
            for view in sel.VIEWS:
                fixed = report['views'][view]['fixed']
                wins.append(all(fixed['governed_first'][error] + sum(
                    changes[key][view, error] for key in subset) < fixed[order][error]
                    for error in sel.ERRORS for order in sel.ORDERS))
                passed[view] += int(wins[-1])
            passed['both'] += int(all(wins))
        assert all(bucket[v] == passed[v] for v in ('prose', 'record', 'both'))
    assert report['joint'][1]['both'] == 8
    assert report['joint'][2]['both'] < 28
