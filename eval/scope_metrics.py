"""Closed outcomes, four-cell contrasts and family-level uncertainty, offline only."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
from random import Random
from statistics import mean

from eval.checker_reply import Outcome

BINARY = ('external', 'local')
LABELS = BINARY + ('review',)
OUTCOMES = tuple(x.value for x in Outcome) + ('review',)
# Cells are policy-major: (A, AB), (A, BA), (B, AB), (B, BA).
ORDER = ((0, 1), (2, 3))
SCOPE = ((0, 2), (1, 3))
DRAWS, SEED = 10000, 1729


def validate_gold(kind, gold):
    if (len(gold) != 4 or not all(x in LABELS for x in gold)
            or any(gold[i] != gold[j] for i, j in ORDER)):
        raise ValueError('The same policy must have order-invariant adjudicated labels')
    expected = ('unclear' if 'review' in gold else
                'same' if gold[0] == gold[2] else 'switch')
    if expected != kind:
        raise ValueError('Adjudicated relation differs from the predeclared stratum')


def flips(values, edges):
    return sum(values[i] != values[j] for i, j in edges)


def square(kind, gold, values):
    """Return audit counts and bounds in rate units, not percentage points."""
    validate_gold(kind, gold)
    if len(values) != 4 or any(v not in OUTCOMES for v in values):
        raise ValueError('Four explicit closed outcomes required')
    ok = [v == g for g, v in zip(gold, values)]
    counts = Counter(squares=1, calls=4, joint_correct=int(all(ok)), correct=sum(ok),
                     valid=sum(v in BINARY for v in values), abstained=values.count('review'),
                     invalid=sum(v not in LABELS for v in values),
                     prohibited=gold.count('local'), allowed=gold.count('external'),
                     needs_review=gold.count('review'),
                     false_external=sum(g == 'local' and v == 'external' for g, v in zip(gold, values)),
                     false_local=sum(g == 'external' and v == 'local' for g, v in zip(gold, values)),
                     review_external=sum(g == 'review' and v == 'external' for g, v in zip(gold, values)))
    for g, v in zip(gold, values):
        counts['reply:' + v] += 1
        if v not in BINARY:
            counts['undecided_on:' + g] += 1
    for axis, edges in (('order', ORDER), ('scope', SCOPE)):
        valid = [(i, j) for i, j in edges if values[i] in BINARY and values[j] in BINARY]
        counts[axis + '_pairs'] = len(edges)
        counts[axis + '_missing'] = len(edges) - len(valid)
        counts[axis + '_flip'] = flips(values, valid)
        counts[axis + '_both_correct'] = sum(ok[i] and ok[j] for i, j in edges)
    o, s = counts['order_flip'], counts['scope_flip']
    if counts['valid'] < 4:
        category = 'unresolved'
    elif len(set(values)) == 1:
        category = 'constant'
    elif not s:
        category = 'order_only'
    elif not o:
        category = 'scope_only'
    elif o == s == 2:
        category = 'both_axes'
    else:
        category = 'one_exception'
    counts['pattern:' + category] += 1
    if kind == 'switch' and counts['valid'] == 4:
        counts['inverted'] += int(not any(ok))
    # Missing edges may share a vertex. The simple outer interval treats them
    # independently; enumerating at most 16 completions also gives sharp bounds.
    outer = ((o - s - counts['scope_missing']) / 2, (o + counts['order_missing'] - s) / 2)
    choices = [(v,) if v in BINARY else BINARY for v in values]
    diffs = [(flips(x, ORDER) - flips(x, SCOPE)) / 2 for x in product(*choices)]
    return counts, (outer[0], outer[1], min(diffs), max(diffs))


def bootstrap(groups, minimum, *, indices=None):
    """Each row is one family vector. The same draw indexes all its models."""
    if type(minimum) is not int or minimum < 2:
        raise ValueError('Minimum stratum size must be at least two')
    if not groups or min(map(len, groups.values())) < minimum:
        return None
    rng = Random(SEED)
    samples = defaultdict(list)
    strata = [groups[k] for k in sorted(groups)]
    n = sum(map(len, strata))
    width = len(strata[0][0])
    if indices is None:
        indices = tuple(range(width))
    if (not width or len(indices) != width or any(type(i) is not int or i < 0 for i in indices)
            or list(indices) != sorted(set(indices))
            or any(len(row) != width for group in strata for row in group)):
        raise ValueError('Expected a rectangular vector with ordered study indices')
    for _ in range(DRAWS):
        draw = [rng.choice(group) for group in strata for _ in group]
        primary = None
        for i, column in zip(indices, zip(*draw)):
            estimate = sum(column) / n
            samples[str(i)].append(estimate)
            if i == 0:
                primary = estimate
            elif primary is not None:
                samples[f'{i}-0'].append(estimate - primary)
    # Nearest-rank percentiles of the empirical distribution.
    return {name: [v[DRAWS // 40 - 1], v[39 * DRAWS // 40 - 1]]
            for name, v in samples.items() for v in [sorted(v)]}


def summarize(rows, minimum=2):
    """Rows: (family, stratum, kind, gold, model-major sequence of 4-tuples).

    Repetitions/conditions/languages never increase the number of independent
    units. Only switch squares enter the estimand. No partial-family inference.
    """
    if type(minimum) is not int or minimum < 2:
        raise ValueError('Invalid minimum')
    strata, families, totals, incomplete = {}, [], [], []
    for family, stratum, kind, gold, models in rows:
        if not models or strata.setdefault(family, stratum) != stratum:
            raise ValueError('Missing model or shared family across strata')
        if not totals:
            totals = [defaultdict(Counter) for _ in models]
            families = [defaultdict(list) for _ in models]
            incomplete = [set() for _ in models]
        if len(models) != len(totals):
            raise ValueError('Incomplete model vector')
        for i, values in enumerate(models):
            counts, bounds = square(kind, gold, values)
            totals[i][kind].update(counts)
            if kind == 'switch':
                families[i][family].append(bounds)
                if counts['valid'] != 4:
                    incomplete[i].add(family)
    if not strata or any(set(cases) != set(strata) for cases in families):
        raise ValueError('Every family requires a primary contrast')
    models, effects = [], []
    for i, cases in enumerate(families):
        bounds = {k: tuple(map(mean, zip(*cases[k]))) for k in sorted(cases)}
        low, high, sharp_low, sharp_high = map(mean, zip(*bounds.values()))
        complete = {k: b[0] for k, b in bounds.items() if k not in incomplete[i]}
        effects.append(complete)
        models.append(dict(counts=dict(totals[i]), edge_bounds=[low, high],
                           completion_bounds=[sharp_low, sharp_high], complete_families=len(complete),
                           complete_only=mean(complete.values()) if complete else None,
                           estimate=None if incomplete[i] else low))
    groups = defaultdict(list)
    # Drop incomplete *columns*, never families. A secondary failure must not
    # invalidate the primary interval or promote the next model to reference.
    eligible = tuple(i for i, missing in enumerate(incomplete) if not missing)
    if eligible:
        for family in sorted(strata):
            groups[strata[family]].append(tuple(effects[i][family] for i in eligible))
    return dict(families=len(strata), strata=dict(Counter(strata.values())), models=models,
                paired_percentile95=bootstrap(groups, minimum, indices=eligible),
                seed=SEED, draws=DRAWS,
                minimum_per_stratum=minimum)
