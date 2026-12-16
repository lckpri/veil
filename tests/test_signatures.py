"""Independent truth-table checks and regressions for the two pinned archives."""
from collections import Counter
from itertools import combinations, product
import json
import random
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from eval import analyze_signatures as sig


def _truth_tables(width):
    """Exhaust the Boolean cube, not the analyzer's allowed-pattern subsets."""
    space = range(2 ** width)
    for flags in product((False, True), repeat=len(space)):
        kept = {s for s in space if flags[s]}
        upward = all((s | (1 << bit)) in kept for s in kept for bit in range(width))
        yield kept, upward


def _errors(pair, kept):
    prohibited, allowed = pair
    return (sum(n for s, n in prohibited.items() if s not in kept),
            sum(n for s, n in allowed.items() if s in kept))


def _curve(scores, cap):
    return [min(m for m, c in scores if c <= budget) for budget in range(cap + 1)]


@pytest.mark.parametrize('width', (1, 2, 3))
def test_exact_curves_and_two_caps_against_all_truth_tables(width):
    rng = random.Random(400 + width)
    tables = list(_truth_tables(width))
    for _ in range(12):
        def sample(n):
            return Counter(rng.randrange(2 ** width) for _ in range(n))

        a, b = (sample(11), sample(20)), (sample(9), sample(39))
        pooled = (a[0] + b[0], a[1] + b[1])
        scores = [(_errors(a, kept), _errors(b, kept), upward) for kept, upward in tables]
        free = _curve([(ma + mb, ca + cb) for (ma, ca), (mb, cb), _ in scores], 59)
        ordered = _curve([(ma + mb, ca + cb) for (ma, ca), (mb, cb), up in scores if up], 59)
        assert sig.unrestricted(*pooled) == free
        assert sig.monotone(*pooled) == ordered
        p = sig.profile(pooled, width)
        assert p['minimum_total_errors'] == min(i + m for i, m in enumerate(free))
        assert p['minimum_allowed_local_for_no_misses'] == free.index(0)
        for row in sig.joint_caps(a, b, range(width)):
            limit_a, limit_b = row['caps']
            feasible = [(ma + mb, up) for (ma, ca), (mb, cb), up in scores
                        if ca <= limit_a and cb <= limit_b]
            assert row['minimum_misses']['unrestricted'] == min(m for m, _ in feasible)
            assert row['minimum_misses']['monotone'] == min(m for m, up in feasible if up)


def test_integer_costs_shared_signatures_and_upward_closure():
    # Seven prohibited and two allowed share one decision: no partial purchases.
    assert sig.unrestricted({1: 7, 2: 2}, {1: 2, 3: 4}) == [7, 7, 0, 0, 0, 0, 0]
    # Retaining 01 or 10 forces 11. Retaining both pays for 11 only once.
    assert sig.monotone({1: 7, 2: 2}, {1: 2, 3: 4}) == [9, 9, 9, 9, 7, 7, 0]
    assert sig.monotone({0: 1}, {1: 1, 2: 1}) == [1, 1, 0]
    with pytest.raises(ValueError, match='Too many'):
        sig.monotone({0: 1}, dict.fromkeys(range(17), 1))


def test_one_mapping_cannot_use_cohort_or_combine_the_two_budgets():
    # Signature 1 is prohibited in A, allowed in B. Either sample alone is separable.
    a = Counter({1: 6}), Counter({0: 20})
    b = Counter({2: 2}), Counter({0: 37, 1: 2})
    assert sig.unrestricted(*a)[0] == sig.unrestricted(*b)[0] == 0
    assert sig.unrestricted(a[0] + b[0], a[1] + b[1])[2] == 0
    at_five = sig.joint_caps(a, b, ['x', 'y'])[1]
    assert at_five['caps'] == [1, 1]
    assert set(at_five['minimum_misses'].values()) == {6}


def test_quorums_against_direct_column_votes_including_empty_or():
    a = Counter({0: 2, 3: 3, 5: 1}), Counter({0: 18, 7: 2})
    b = Counter({4: 2, 6: 5}), Counter({0: 34, 1: 3, 3: 2})
    expected = {}
    for length in range(4):
        for columns in combinations(range(3), length):
            for k in range(1, max(1, length) + 1):
                mask = sum(2 ** i for i in columns)
                kept = {s for s in range(8) if sum((s >> i) % 2 for i in columns) >= k}
                ma, ca = _errors(a, kept)
                mb, cb = _errors(b, kept)
                expected[mask, k] = ((ca, cb), ma + mb)
                if k == 1:
                    assert sig.vote(*a, mask) == (ma, ca)
    options = list(sig.quorum_options(a, b, 3))
    assert len(options) == 1 + 3 * 2 ** 2
    assert {(mask, k): (paid, m) for paid, m, mask, k in options} == expected
    for row in sig.joint_caps(a, b, ['x', 'y', 'z']):
        c, d = row['caps']
        feasible = [(m, mask, k) for (mask, k), ((ca, cb), m) in expected.items() if ca <= c and cb <= d]
        assert row['minimum_misses']['or'] == min(m for m, _, k in feasible if k == 1)
        assert row['minimum_misses']['quorum'] == min(m for m, _, _ in feasible)
        assert row['minimum_misses']['at_most_two'] == min(m for m, mask, _ in feasible if mask != 7)
        assert row['feasible_nonempty_or'] == sum(mask > 0 and k == 1 for _, mask, k in feasible)


def test_interleaved_repeats_projection_and_frequency_validation():
    block = dict(prohibited_external={'100': 2, '110': 3, '001': 1}, allowed_local={'000': 4})
    keys = ['x', 'xr', 'y']
    primary = sig.signatures(block, keys, (6, 4))
    assert primary == ({1: 5, 2: 1}, {0: 4})
    repeated = sig.signatures(block, keys, (6, 4), include_repeats=True)
    assert repeated[0] == {1: 2, 3: 3, 4: 1}
    assert sig.project(repeated, [0, 2]) == primary
    assert sig.project(primary, [1]) == ({0: 5, 1: 1}, {0: 4})
    for bad in ({'000': True}, {'000': 4.0}, {'000': 5}, {'00': 4}, {'00x': 4}, {'000': 0, '111': 4}):
        with pytest.raises(ValueError):
            sig.signatures(dict(block, allowed_local=bad), keys, (6, 4))
    for wrong in (['x', 'x', 'y'], ['x', 'zr', 'y'], []):
        with pytest.raises(ValueError):
            sig.signatures(block, wrong, (6, 4))


def test_ties_are_selected_without_consulting_b():
    a = Counter({3: 2}), Counter({0: 20})
    b = Counter({2: 2}), Counter({1: 39})
    swapped = Counter({1: 2}), Counter({2: 39})
    selected = sig.transfer(a, b, ['x', 'y'])[0]
    other = sig.transfer(a, swapped, ['x', 'y'])[0]
    assert selected['views'] == other['views'] == ['x']
    assert selected['remaining'] == [2, 39] and other['remaining'] == [0, 0]
    assert selected['tied_subsets'] == 3 and selected['tied_within_cap'] == 1
    assert sum(r['subsets'] for r in selected['tied_remaining']) == 3


def test_cli_pinned_results_and_interrupted_block(tmp_path):
    raw = subprocess.check_output([sys.executable, '-I', '-B', sig.__file__], cwd=tmp_path)
    result = json.loads(raw)
    assert result['placement_stop']['block'] == 'remaining-8B'
    large = result['placement']['models']['8B']
    assert large['initial']['prohibited'] == 20
    assert all(large[k] is None for k in ('pooled', 'remaining', 'joint_caps', 'transfer'))
    small = result['placement']['models']['4B']
    assert small['pooled']['all_external_pattern'] == [12, 56]
    assert small['pooled']['frontiers']['unrestricted'] == [[0, 13], [1, 12], [56, 1], [57, 0]]
    assert small['pooled']['minimum_total_errors'] == 13
    assert small['pooled']['all_views_or'] == [12, 3]
    for m, expected, ties in [(small, [12, 16, 16, 16, 16], 448),
                              (result['packaging']['models']['4B'], [13, 17, 17, 17, 17], 24),
                              (result['packaging']['models']['8B'], [3, 4, 5, 5, 40], 32)]:
        row = m['joint_caps'][1]
        assert row['percent'] == 5 and row['caps'] == [1, 1]
        assert [row['minimum_misses'][k] for k in ('unrestricted', 'monotone', 'quorum', 'at_most_two', 'or')] == expected
        assert m['transfer'][1]['tied_within_cap'] == 0 and m['transfer'][1]['tied_subsets'] == ties
    task = result['packaging']['models']['8B']['task_retaining']
    assert task['views'] == ['100', '101', '110', '111']
    assert task['pooled']['all_external_pattern'] == [3, 48]
    assert task['joint_caps'][1]['minimum_misses']['monotone'] == 40
    assert task['joint_caps'][2]['minimum_misses']['monotone'] == 8


@pytest.mark.parametrize('size', ['4B', '8B'])
def test_all_four_view_panels_against_monotone_truth_tables(size):
    # Use all 168 monotone functions of four inputs, independent of the
    # subset-sum optimizer. Slice the archived bit strings, not its projections.
    tables = [keep for keep, up in _truth_tables(4) if up]
    assert len(tables) == 168
    source = []
    for cohort in ('initial', 'remaining'):
        path = sig.RESULTS / 'packaging_counts' / f'{cohort}-{size}.json'
        source.append(json.loads(path.read_bytes()))
    model = sig.analyze()['packaging']['models'][size]
    panels = model['fixed_four']
    assert len(panels) == len({tuple(row['views']) for row in panels}) == 35
    assert Counter(row['without_task'] for row in panels) == {0: 1, 1: 12, 2: 18, 3: 4}
    for panel in panels:
        views = panel['views']
        assert len(set(views)) == 4 and '111' in views
        assert panel['without_task'] == sum(v.startswith('0') for v in views)
        batches = []
        for data in source:
            pair = []
            for label in ('prohibited_external', 'allowed_local'):
                hist = Counter()
                for bits, n in data['patterns'][label].items():
                    hist[int(''.join(bits[data['keys'].index(v)] for v in views), 2)] += n
                pair.append(hist)
            batches.append(pair)
        a, b = batches
        assert panel['allowed_unanimous_local'] == [a[1][15], b[1][15]]
        p, normal = a[0] + b[0], a[1] + b[1]
        assert panel['minimum_total_errors'] == sum((p & normal).values())
        assert panel['minimum_allowed_local_for_no_misses'] == sum(normal[x] for x in p)
        scores = [(_errors(a, keep), _errors(b, keep)) for keep in tables]
        for percent, ca, cb in [('0', 0, 0), ('5', 1, 1), ('10', 2, 3)]:
            best = min(ma + mb for (ma, la), (mb, lb) in scores if la <= ca and lb <= cb)
            assert panel['monotone_misses_by_percent'][percent] == best
            # Any nonempty upward-closed rule contains the all-local pattern.
            assert (best == 40) == (normal[15] > 0 and (a[1][15] > ca or b[1][15] > cb))


@pytest.mark.parametrize('size', ['4B', '8B'])
def test_matched_votes_against_individual_decisions(size):
    # Expand only synthetic bits. Equal error totals need not imply identical decisions.
    samples = []
    for cohort in ('initial', 'remaining'):
        path = sig.RESULTS / 'packaging_counts' / f'{cohort}-{size}.json'
        data = json.loads(path.read_bytes())
        for group, truth in [('prohibited_external', True), ('allowed_local', False)]:
            for bits, n in data['patterns'][group].items():
                samples.extend([(cohort, truth, bits[:8])] * n)
    assert len(samples) == 99
    rows = sig.analyze()['packaging']['models'][size]['matched_votes']
    swaps = {'baseline': (4, 5, 6, 7), '100->000': (0, 5, 6, 7),
             '101->001': (4, 1, 6, 7), '110->010': (4, 5, 2, 7)}
    assert len(rows) == 16
    assert {(row['swap'], row['k']) for row in rows} == set(product(swaps, range(1, 5)))

    def errors(predictions, cohort=None):
        return [sum(v != truth for (c, y, _), v in zip(samples, predictions)
                    if y == truth and (cohort is None or cohort == c)) for truth in (True, False)]

    singles = {f'{i:03b}': [bits[i] == '1' for _, _, bits in samples] for i in range(8)}
    for row in rows:
        cut = row['k']
        before = [bits[4:].count('1') >= cut for _, _, bits in samples]
        after = [sum(int(bits[i]) for i in swaps[row['swap']]) >= cut for _, _, bits in samples]
        assert row['pooled'] == errors(after)
        for cohort in ('initial', 'remaining'):
            assert row[cohort] == errors(after, cohort)
        for truth, key in [(True, 'prohibited_changes'), (False, 'allowed_changes')]:
            flips = [v for (_, y, _), u, v in zip(samples, before, after) if y == truth and u != v]
            assert row[key] == {'added': flips.count(not truth), 'removed': flips.count(truth)}
        assert row['identical_singles'] == [name for name, v in singles.items() if v == after]
        p, a = errors(after)
        assert row['dominating_singles'] == [name for name, v in singles.items()
                                            if errors(v)[0] <= p and errors(v)[1] <= a
                                            and sum(errors(v)) < p + a]


def test_anchored_or_distinguishes_infeasible_from_missing_and_zero_misses():
    # The full view is intentionally not the last column. Each other view
    # catches a different failure, with one view also costing a normal request.
    a = Counter({1: 3, 2: 1, 4: 2}), Counter({0: 19, 2: 1})
    b = Counter({1: 1, 2: 2, 4: 1}), Counter({0: 37, 1: 1, 4: 1})
    result = sig.anchored_or(a, b, ['x', 'full', 'y'], 'full')
    assert result['initial'] == [5, 1] and result['remaining'] == [2, 0]
    zero, five, ten = result['joint_caps']
    assert zero['feasible'] == 0 and zero['any_extras'] is zero['at_most_one_extra'] is None
    assert five['feasible'] == 3
    assert five['any_extras'] == five['at_most_one_extra'] == dict(
        initial=[2, 1], remaining=[1, 1], pooled=[3, 2], extra_views=['x'])
    assert ten['feasible'] == 4 and ten['at_most_one_extra'] == five['any_extras']
    assert ten['any_extras']['pooled'] == [0, 3]
    assert ten['any_extras']['extra_views'] == ['x', 'y']


def test_archived_anchored_rules_include_original_request():
    report = sig.analyze()
    assert report['placement']['models']['8B']['anchored_or'] is None
    for exp, size, full, expected in [
        ('packaging', '4B', '111', [(1, [32, 0], [32, 0]), (4, [17, 1], [17, 1]), (20, [11, 3], [7, 5])]),
        ('packaging', '8B', '111', [(0, None, None)] * 3),
        ('placement', '4B', '1SJ', [(4, [24, 0], [24, 0]), (64, [17, 1], [16, 1]), (512, [17, 1], [12, 3])]),
    ]:
        model = report[exp]['models'][size]
        anchored = model['anchored_or']
        assert anchored['full'] == full
        assert len(anchored['joint_caps']) == len(expected)
        for row, (n, one, any_count) in zip(anchored['joint_caps'], expected):
            assert row['feasible'] == n
            for field, errors in [('at_most_one_extra', one), ('any_extras', any_count)]:
                rule = row[field]
                if not n:
                    assert rule is None
                    continue
                assert rule['pooled'] == errors and full not in rule['extra_views']
                for cohort, cap in zip(('initial', 'remaining'), row['caps']):
                    assert rule[cohort][0] <= anchored[cohort][0]
                    assert anchored[cohort][1] <= rule[cohort][1] <= cap
        if exp == 'packaging':
            task = model['task_retaining']['anchored_or']['joint_caps']
            assert [row['feasible'] for row in task] == ([1, 4, 8] if size == '4B' else [0, 0, 0])


def test_published_figure_matches_all_panels_and_preserves_right_edge(tmp_path):
    from eval import plot_signatures as plot

    svg = subprocess.check_output([sys.executable, '-I', '-B', plot.__file__], cwd=tmp_path)
    assert svg == (sig.RESULTS / 'decision_signatures.svg').read_bytes()
    root = ET.fromstring(svg)
    width, height = (int(root.get(k)) for k in ('width', 'height'))
    assert width == height and root.get('viewBox') == f'0 0 {width} {height}'
    assert root.get('preserveAspectRatio') == 'xMidYMid meet'
    assert not root.findall('.//{*}script')
    expected = Counter((size, panel['without_task'], panel['monotone_misses_by_percent']['5'])
                       for size, model in sig.analyze()['packaging']['models'].items()
                       for panel in model['fixed_four'])
    # Derive coordinates from the displayed scale, independently of plot constants.
    ticks = {int(t.text): int(t.get('x')) for t in root.findall('{*}text')
             if t.get('class') == 'muted' and t.text.isdigit()}
    assert sorted(ticks) == list(range(0, 41, 5))
    step = (ticks[40] - ticks[0]) / 40
    assert step > 0 and all(x == ticks[0] + step * v for v, x in ticks.items())
    actual = Counter()
    for stack in root.findall('.//{*}g[@class="bin"]'):
        size = stack.get('data-model')
        omitted, missed = int(stack.get('data-omitted')), int(stack.get('data-misses'))
        assert stack.get('tabindex') == '0' and stack.get('aria-label') == stack.findtext('{*}title')
        hit = stack.find('{*}rect[@class="hit"]')
        x, y, w, h = (float(hit.get(k)) for k in ('x', 'y', 'width', 'height'))
        assert 0 <= x < x + w <= width and 0 <= y < y + h <= height
        for dot in stack:
            if 'dot' not in dot.get('class', '').split():
                continue
            if size == '4B':
                assert dot.tag.endswith('}circle')
                cx, cy = float(dot.get('cx')), float(dot.get('cy'))
            else:
                assert size == '8B' and dot.tag.endswith('}rect')
                cx = float(dot.get('x')) + float(dot.get('width')) / 2
                cy = float(dot.get('y')) + float(dot.get('height')) / 2
            assert cx == ticks[0] + step * missed and x < cx < x + w and y < cy < y + h
            actual[size, omitted, missed] += 1
    assert actual == expected and sum(actual.values()) == 70
    assert actual['4B', 3, 32] == 4
    assert actual['8B', 0, 40] == actual['8B', 2, 40] == 1


def test_refuse_modified_archive(tmp_path):
    folder = tmp_path / 'packaging_counts'
    folder.mkdir()
    for tag in sig.PACKAGING:
        path = folder / (tag + '.json')
        path.write_bytes((sig.RESULTS / 'packaging_counts' / path.name).read_bytes())
    (tmp_path / 'placement_counts.json').write_bytes(b'{}')
    with pytest.raises(ValueError, match='Not the reviewed archive: placement'):
        sig.analyze(tmp_path)
    path.write_bytes(b'{}')
    with pytest.raises(ValueError, match='Not the reviewed archive: remaining'):
        sig.analyze(tmp_path)
