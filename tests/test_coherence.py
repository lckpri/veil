"""Direct group-by checks for the historical rule persistence diagnostic."""
from collections import Counter
from itertools import combinations, product

import pytest

from eval import analyze_coherence as c


def test_matches_are_distinct_and_cover_each_reference_direction():
    for ban, final in product('01', repeat=2):
        values = {'D': '01'.replace(final, ''), 'F': final}
        expected = {k: [] for k in c.RULES}
        for role, order in product('DF', ('DF', 'FD')):
            chosen = (order[0], order[1], role, 'DF'.replace(role, ''), 'D', 'F')
            for name, r in zip(c.RULES, chosen):
                expected[name].append(values[r] == ban)
        assert len(set(c.labels(ban, final).values())) == 6
        assert c.labels(ban, final) == {k: tuple(v) for k, v in expected.items()}


def test_all_256_binary_hit_sets_by_unordered_pairs():
    for cube in product(('first', 'other'), repeat=8):
        points = [tuple(map(int, f'{i:03b}'[::-1])) for i, s in enumerate(cube) if s == 'first']
        counts = Counter('+'.join(k for k, a, b in zip(c.AXES, p, q) if a != b)
                         for p, q in combinations(points, 2))
        result = c.profile([cube], 'first')
        assert result['hits'] == len(points)
        assert all(result['both'][k] == counts[k] for k in c.MASKS.values())
        assert all(result['single_side_only'][k] + 2 * counts[k] == len(points)
                   for k in c.MASKS.values())
        assert result['fixed_mention_hits'][4] == sum(all(s == 'first' for s in face)
                                                        for face in (cube[:4], cube[4:]))


def test_projection_from_each_original_cell():
    data = c.archive.protocol()
    actual = c.analyze()
    for view in c.archive.VIEWS:
        counter, sizes = Counter(), Counter()
        for hist in data['patterns'].values():
            for bits, n in hist.items():
                wins = Counter()
                for key, code in zip(data['order'], bits):
                    ban, final, _, mention, order, fmt = key.split('.')
                    if view == fmt:
                        value = final if order.startswith('F') else '01'.replace(final, '')
                        wins[ban, final, mention] += (code == data['codes']['local']) == (ban == value)
                hits = [k for k, v in wins.items() if v == 4]
                sizes[len(hits)] += n
                for x, y in combinations(hits, 2):
                    counter['+'.join(k for k, a, b in zip(c.AXES, x, y) if a != b)] += n
        block = actual[view]['first']
        assert all(block['both'][k] == counter[k] for k in c.MASKS.values())
        assert block['localized_hits'] == [sizes[i] for i in range(9)]
        assert block['hits'] == {'prose': 26, 'record': 63}[view]
        assert block['fixed_mention_hits'][4] == int(view == 'record')
        assert block['localized_hits'][8] == 0
        assert actual[view]['scope']['hits'] == {'prose': 5, 'record': 2}[view]
        assert actual[view]['opposite']['hits'] == 0


def test_incomplete_or_wrong_rule_is_not_a_negative_result():
    for invalid, name in [([], 'first'), ([('first',) * 7], 'first'),
                          ([('other',) * 8], 'guess'), ([('missing',) * 8], 'scope')]:
        with pytest.raises(ValueError):
            c.profile(invalid, name)


def test_intermediate_edits_are_not_inferred_from_diagonal_endpoints():
    # Group the four vertices by ban, assignment and applicability wording.
    for hitset in product((False, True), repeat=8):
        cube = tuple('first' if ok else 'other' for ok in hitset)
        paths = c.profile([cube], 'first')['material_paths']
        counts = Counter()
        orientation = Counter()
        for face in (hitset[:4], hitset[4:]):
            for pos in range(4):
                if not face[pos]:
                    continue
                orientation['draft' if pos in (1, 2) else 'final'] += 1
                if not face[3 - pos]:
                    continue
                neighbors = [face[i] for i in range(4) if i not in (pos, 3 - pos)]
                counts[sum(neighbors)] += 1
        assert paths['banned_role'] == dict(draft=orientation['draft'], final=orientation['final'])
        assert paths['neither'] == counts[0]
        assert paths['ban_only'] + paths['assignment_only'] == counts[1]
        assert paths['both'] == counts[2]
    data = c.analyze()
    for view, expected in [('record', (63, 40, 28, 4, 4, 4)), ('prose', (26, 6, 4, 1, 1, 0))]:
        paths = data[view]['first']['material_paths']
        assert tuple(paths[k] for k in ('starts', 'endpoint', 'neither', 'ban_only', 'assignment_only', 'both')) == expected
