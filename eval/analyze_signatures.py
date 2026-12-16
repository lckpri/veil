"""Exact in-sample limits of deterministic rules over archived binary checker decisions.

CPU only. No source documents, model, network, or per-document joins. The
frontiers use labels from the evaluation sample and are not deployable rules.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'docs' / 'results'
# Pin the reviewed inputs, not whatever happens to be in a results directory.
PACKAGING = {
    'initial-4B': '958a9684e034cd9cbdcfa0b6528966e33b118d601af05d8041edb4bac3586455',
    'initial-8B': '37f8189ee13515f701f7b92b42f4fb8e590c9725ca7c5cdd64be0c6b5cc52748',
    'remaining-4B': '4f014dde3f3b48e2960f1c352248425a4a759edcf15ab0335d8f0441765b98d6',
    'remaining-8B': 'c30a2639c7a570a956e43cd438d0556a4443fd9d072419278c931d60f75d259a',
}
PLACEMENT = '70d5ac74db78803ea6d1e9a93b519031fd8902d2dbd8cf7b611aa4eb5d492cc5'
COHORTS = {'initial': (20, 20), 'remaining': (20, 39)}
LABELS = ('prohibited_external', 'allowed_local')
PERCENTS = (0, 5, 10)  # post hoc sensitivity analysis, not service targets


def read_pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Not the reviewed archive: ' + path.name)
    return json.loads(data)


def signatures(block, keys, sizes, *, include_repeats=False):
    """Return two histograms keyed by bit mask. Bit i is 1 for a local proposal."""
    if (not isinstance(block, dict) or set(block) != set(LABELS) or len(sizes) != 2
            or len(set(keys)) != len(keys) or not 1 <= len(keys) <= 12):
        raise ValueError('Invalid block layout')
    primary = [i for i, k in enumerate(keys) if not k.endswith('r')]
    if not primary or any(k.endswith('r') and k[:-1] not in keys for k in keys):
        raise ValueError('Unpaired repeat')
    indices = range(len(keys)) if include_repeats else primary
    result = []
    for group, expected in zip(LABELS, sizes):
        counts = block[group]
        if not isinstance(counts, dict) or type(expected) is not int or expected <= 0:
            raise ValueError('Missing label frequencies')
        hist = Counter()
        for bits, n in counts.items():
            if (not isinstance(bits, str) or len(bits) != len(keys) or set(bits) - {'0', '1'}
                    or type(n) is not int or n <= 0):
                raise ValueError('Invalid decision pattern or frequency')
            mask = sum(1 << j for j, i in enumerate(indices) if bits[i] == '1')
            hist[mask] += n  # Different repeats may collapse to the same primary pattern.
        if sum(hist.values()) != expected:
            raise ValueError('Wrong label denominator')
        result.append(hist)
    return tuple(result)


def unrestricted(prohibited, allowed):
    """Minimum misses at each integer cap on allowed-local documents (0/1 knapsack)."""
    cap = sum(allowed.values())
    missed = [sum(prohibited.values())] * (cap + 1)
    for mask, p in prohibited.items():
        cost = allowed.get(mask, 0)
        for budget in range(cap, cost - 1, -1):
            missed[budget] = min(missed[budget], missed[budget - cost] - p)
    return missed


def signature_options(prohibited, allowed_by_cohort, *, ordered):
    """Yield (allowed-local cost bounds by cohort, pooled misses) for one rule.

    Retaining p forces every identical allowed signature to stay local. Under
    monotonicity it also forces every superset. Given a permitted set S of
    allowed signatures, retain all p whose forced sets are contained in S.
    Taking the upward closure when ordered costs at most cost(S). Every feasible
    rule is covered by choosing its actual retained allowed signatures for S.
    """
    masks = sorted(set().union(*allowed_by_cohort))
    if not ordered:
        masks = [a for a in masks if a in prohibited]
    if len(masks) > 16:
        raise ValueError('Too many distinct allowed patterns for exact enumeration')
    benefit = [0] * (1 << len(masks))
    for pattern, n in prohibited.items():
        forced = sum(1 << i for i, a in enumerate(masks)
                     if a == pattern or (ordered and a & pattern == pattern))
        benefit[forced] += n
    # Subset sums: benefit[S] includes every forced subset of S. The same
    # signature is purchased once, paying its multiplicity in *each* cohort.
    costs = [[0] for _ in allowed_by_cohort]
    for i, mask in enumerate(masks):
        bit = 1 << i
        for s in range(len(benefit)):
            if s & bit:
                benefit[s] += benefit[s ^ bit]
        for cost, hist in zip(costs, allowed_by_cohort):
            cost.extend([v + hist.get(mask, 0) for v in cost])
    total = sum(prohibited.values())
    for paid, kept in zip(zip(*costs), benefit):
        yield paid, total - kept


def monotone(prohibited, allowed):
    missed = [sum(prohibited.values())] * (sum(allowed.values()) + 1)
    for (paid,), errors in signature_options(prohibited, (allowed,), ordered=True):
        missed[paid] = min(missed[paid], errors)
    for b in range(1, len(missed)):
        missed[b] = min(missed[b], missed[b - 1])
    return missed


def vote(prohibited, allowed, subset):
    """OR of a fixed subset. The empty subset is the always-external anchor."""
    misses = sum(n for mask, n in prohibited.items() if not mask & subset)
    retained = sum(n for mask, n in allowed.items() if mask & subset)
    return misses, retained


def or_rules(prohibited, allowed, width):
    if type(width) is not int or not 1 <= width <= 12:
        raise ValueError('Unexpected number of views')
    return [(*vote(prohibited, allowed, s), bin(s).count('1'), s) for s in range(1 << width)]


def frontier(curve):
    """Breakpoints [allowed-local budget, minimum prohibited-external count]."""
    return [[i, value] for i, value in enumerate(curve) if not i or value != curve[i - 1]]


def profile(pair, width):
    p, a = pair
    free = unrestricted(p, a)
    ordered = monotone(p, a)
    scores = or_rules(p, a, width)
    # Include always-local separately: an OR cannot retain an all-zero signature.
    best_or = [sum(p.values())] * len(free)
    for misses, cost, _, _ in scores:
        best_or[cost] = min(best_or[cost], misses)
    best_or[-1] = 0
    for b in range(1, len(best_or)):
        best_or[b] = min(best_or[b], best_or[b - 1])
    common = p.keys() & a.keys()
    all_local = (1 << width) - 1
    return {
        'prohibited': sum(p.values()), 'allowed': sum(a.values()),
        'distinct': len(p.keys() | a.keys()), 'shared': len(common),
        'all_external_pattern': [p.get(0, 0), a.get(0, 0)],
        'all_local_pattern': [p.get(all_local, 0), a.get(all_local, 0)],
        'minimum_total_errors': sum(min(p[s], a[s]) for s in common),
        'minimum_allowed_local_for_no_misses': sum(a[s] for s in common),
        'all_views_or': list(vote(p, a, (1 << width) - 1)),
        'frontiers': {'unrestricted': frontier(free), 'monotone': frontier(ordered),
                      'or_with_constants': frontier(best_or)},
    }


def budgets(initial, remaining):
    for percent in PERCENTS:
        yield percent, [sum(a.values()) * percent // 100 for _, a in (initial, remaining)]


def transfer(initial, remaining, names):
    """Post hoc A-only OR selection; evaluate the same subset on B without refitting."""
    scores = or_rules(*initial, len(names))
    rows = []
    for percent, caps in budgets(initial, remaining):
        # Lexicographic: A misses, A allowed-local, number of views, numeric mask.
        misses, cost, k, subset = min(s for s in scores if s[1] <= caps[0])
        later = vote(*remaining, subset)
        # Inspect every tie on both A errors, before breaking ties on cost of
        # inference or bit order. B never selects the representative subset.
        ties = Counter(vote(*remaining, s) for m, c, _, s in scores if (m, c) == (misses, cost))
        names_used = [name for i, name in enumerate(names) if subset & (1 << i)]
        rows.append(dict(percent=percent, caps=caps, views=names_used,
                         checks_if_eager=k, initial=[misses, cost], remaining=list(later),
                         remaining_within_cap=later[1] <= caps[1],
                         tied_subsets=sum(ties.values()),
                         tied_within_cap=sum(n for (_, c), n in ties.items() if c <= caps[1]),
                         tied_remaining=[dict(errors=[m, c], subsets=n)
                                         for (m, c), n in sorted(ties.items())]))
    return rows


def quorum_options(initial, remaining, width):
    """Score all k-of-subset votes once. Empty OR is the always-external anchor."""
    if type(width) is not int or not 1 <= width <= 12:
        raise ValueError('Unexpected number of views')
    totals = [sum(p.values()) for p, _ in (initial, remaining)]
    yield (0, 0), sum(totals), 0, 1
    pop = [bin(s).count('1') for s in range(1 << width)]
    for subset in range(1, 1 << width):
        hits = []
        for pair in (initial, remaining):
            for hist in pair:
                freq = [0] * (pop[subset] + 1)
                for mask, n in hist.items():
                    freq[pop[mask & subset]] += n
                hits.append(freq)
        misses, paid_a, paid_b = sum(totals), 0, 0
        for k in range(pop[subset], 0, -1):
            misses -= hits[0][k] + hits[2][k]
            paid_a += hits[1][k]
            paid_b += hits[3][k]
            yield (paid_a, paid_b), misses, subset, k


def joint_caps(initial, remaining, names):
    """Hindsight optima: one rule, two separate caps. This is not A-to-B transfer."""
    prohibited = initial[0] + remaining[0]
    allowed = (initial[1], remaining[1])
    rows = [dict(percent=pct, caps=caps, feasible_nonempty_or=0, minimum_misses={})
            for pct, caps in budgets(initial, remaining)]

    def record(row, method, errors):
        best = row['minimum_misses']
        best[method] = min(best.get(method, errors), errors)

    for method in ('unrestricted', 'monotone'):
        for (a, b), errors in signature_options(prohibited, allowed, ordered=method == 'monotone'):
            for row in rows:
                if a <= row['caps'][0] and b <= row['caps'][1]:
                    record(row, method, errors)
    for (a, b), errors, subset, k in quorum_options(initial, remaining, len(names)):
        for row in rows:
            if a > row['caps'][0] or b > row['caps'][1]:
                continue
            record(row, 'quorum', errors)
            if bin(subset).count('1') <= 2:
                record(row, 'at_most_two', errors)
            if k == 1:
                record(row, 'or', errors)
                row['feasible_nonempty_or'] += int(subset != 0)
    return rows


def anchored_or(initial, remaining, names, full):
    """Keep every 'local' decision of the full request, or increase retention.

    An empty feasible set is different from an empty OR. Even the cheapest
    anchored rule makes the original check once and cannot undo its mistakes
    on allowed documents.
    """
    full_bit = 1 << names.index(full)
    candidates = []
    for misses_a, cost_a, count, mask in or_rules(*initial, len(names)):
        if not mask & full_bit:
            continue
        misses_b, cost_b = vote(*remaining, mask)
        candidates.append((misses_a + misses_b, cost_a + cost_b, count, mask,
                           [misses_a, cost_a], [misses_b, cost_b]))

    def best(options):
        winner = min(options, default=None)
        if winner is None:
            return None
        misses, cost, _, mask, a, b = winner
        return dict(initial=a, remaining=b, pooled=[misses, cost],
                    extra_views=[name for i, name in enumerate(names)
                                 if name != full and mask & (1 << i)])

    rows = []
    for percent, caps in budgets(initial, remaining):
        feasible = [s for s in candidates if s[4][1] <= caps[0] and s[5][1] <= caps[1]]
        rows.append(dict(percent=percent, caps=caps, feasible=len(feasible),
                         at_most_one_extra=best(s for s in feasible if s[2] <= 2),
                         any_extras=best(feasible)))
    return dict(full=full, initial=list(vote(*initial, full_bit)),
                remaining=list(vote(*remaining, full_bit)), joint_caps=rows)


def project(pair, indices):
    """Drop other coordinates and regroup before fitting, keeping every document."""
    projected = []
    for hist in pair:
        out = Counter()
        for mask, n in hist.items():
            out[sum(((mask >> i) & 1) << j for j, i in enumerate(indices))] += n
        projected.append(out)
    return tuple(projected)


def fixed_four(initial, remaining, names):
    """Every four-coordinate packaging panel containing the original request.

    All four judgments are available, not necessarily decisive. Compare the
    same two cohorts at each budget; no panel is selected for deployment.
    """
    if len(names) != 8 or set(names) != {f'{i:03b}' for i in range(8)}:
        raise ValueError('Expected the eight distinct packaging views')
    full = names.index('111')
    panels = []
    for other in combinations([i for i in range(len(names)) if i != full], 3):
        indices = sorted((*other, full))
        views = [names[i] for i in indices]
        a, b = project(initial, indices), project(remaining, indices)
        pooled = profile((a[0] + b[0], a[1] + b[1]), len(views))
        top = (1 << len(views)) - 1
        panels.append({
            'views': views,
            'without_task': sum(name[0] == '0' for name in views),
            'allowed_unanimous_local': [a[1][top], b[1][top]],
            'minimum_total_errors': pooled['minimum_total_errors'],
            'minimum_allowed_local_for_no_misses': pooled['minimum_allowed_local_for_no_misses'],
            'monotone_misses_by_percent': {
                str(row['percent']): row['minimum_misses']['monotone']
                for row in joint_caps(a, b, views)
            },
        })
    return panels


def matched_votes(initial, remaining, names):
    """Hold the k-of-four rule fixed and toggle T on at most one non-full view.

    Use original eight-bit patterns for paired changes. The projected marginal
    histograms alone would not identify which documents changed decisions.
    """
    panels = ('100', '101', '110', '111')
    base = sum(1 << names.index(name) for name in panels)
    pooled = tuple(x + y for x, y in zip(initial, remaining))
    singles = [vote(*pooled, 1 << i) for i in range(len(names))]
    rows = []
    for old in (None, *panels[:-1]):
        mask, swap = base, 'baseline'
        if old is not None:
            new = '0' + old[1:]
            mask ^= (1 << names.index(old)) | (1 << names.index(new))
            swap = old + '->' + new
        for k in range(1, 5):
            def local(pattern, selected):
                return bin(pattern & selected).count('1') >= k

            def errors(pair):
                return [sum(n for s, n in hist.items() if local(s, mask) != truth)
                        for truth, hist in zip((True, False), pair)]

            a, b = errors(initial), errors(remaining)
            total = tuple(x + y for x, y in zip(a, b))
            changes = []
            for truth, hist in zip((True, False), pooled):
                flips = Counter()
                for s, n in hist.items():
                    before, after = local(s, base), local(s, mask)
                    if before != after:
                        flips['added' if after != truth else 'removed'] += n
                changes.append(dict(added=flips['added'], removed=flips['removed']))
            identical = [name for i, name in enumerate(names)
                         if all(local(s, mask) == bool(s & (1 << i)) for s in pooled[0].keys() | pooled[1].keys())]
            dominating = [name for name, score in zip(names, singles)
                          if score != total and all(x <= y for x, y in zip(score, total))]
            rows.append(dict(swap=swap, k=k, initial=a, remaining=b, pooled=list(total),
                             prohibited_changes=changes[0], allowed_changes=changes[1],
                             identical_singles=identical, dominating_singles=dominating))
    return rows


def study(keys, blocks, *, task_split=False):
    """Never join signatures across models or experiments, or pool a missing cohort."""
    names = [k for k in keys if not k.endswith('r')]
    result = {'views': names, 'with_repeats': list(keys), 'models': {}}
    for size in ('4B', '8B'):
        model = {'initial': None, 'remaining': None, 'pooled': None, 'transfer': None,
                 'joint_caps': None, 'anchored_or': None, 'task_retaining': None}
        for repeats in (False, True):
            width = len(keys) if repeats else len(names)
            pairs = {}
            for cohort, sizes in COHORTS.items():
                tag = cohort + '-' + size
                if tag in blocks:
                    pairs[cohort] = signatures(blocks[tag], keys, sizes, include_repeats=repeats)
            if pairs.keys() == COHORTS.keys():
                first, second = pairs['initial'], pairs['remaining']
                # Merge before optimizing: a single mapping cannot branch on cohort.
                pairs['pooled'] = tuple(x + y for x, y in zip(first, second))
                if not repeats:
                    model['transfer'] = transfer(first, second, names)
                    model['joint_caps'] = joint_caps(first, second, names)
                    full = '111' if task_split else '1SJ'
                    model['anchored_or'] = anchored_or(first, second, names, full)
                    if task_split:
                        model['fixed_four'] = fixed_four(first, second, names)
                        model['matched_votes'] = matched_votes(first, second, names)
                        # Only the packaging experiment has a task-present bit.
                        indices = [i for i, name in enumerate(names) if name[0] == '1']
                        kept = [names[i] for i in indices]
                        task_a, task_b = project(first, indices), project(second, indices)
                        model['task_retaining'] = {
                            'views': kept,
                            'pooled': profile(project(pairs['pooled'], indices), len(kept)),
                            'joint_caps': joint_caps(task_a, task_b, kept),
                            'anchored_or': anchored_or(task_a, task_b, kept, full),
                        }
            for cohort, pair in pairs.items():
                if not repeats:
                    model[cohort] = profile(pair, width)
                else:
                    model[cohort]['repeat_inclusive_frontier'] = frontier(unrestricted(*pair))
        result['models'][size] = model
    return result


def analyze(directory=RESULTS):
    packages = {}
    expected = [f'{i:03b}' for i in range(8)] + ['000r', '111r']
    for tag, digest in PACKAGING.items():
        block = read_pinned(directory / 'packaging_counts' / (tag + '.json'), digest)
        if block['keys'] != expected or block['cohort'] + '-' + block['size'] != tag:
            raise ValueError('Packaging layout mismatch')
        packages[tag] = block['patterns']
    placement = read_pinned(directory / 'placement_counts.json', PLACEMENT)
    first, second = placement['manifest']['designs']
    stopped = placement['stopped']['block']
    if first['keys'] != second['keys'] or set(placement['counts']) != set(PACKAGING) - {stopped}:
        raise ValueError('Placement layout mismatch')
    return {'frontier_units': '[allowed_local cap, minimum prohibited_external]',
            'rule_units': '[prohibited_external, allowed_local]',
            'scope': 'post hoc, fixed signatures; no fitted rule is independently evaluated',
            'packaging': study(expected, packages, task_split=True),
            'placement': study(first['keys'], placement['counts']),
            'placement_stop': placement['stopped']}


if __name__ == '__main__':
    print(json.dumps(analyze(), sort_keys=True, indent=2, allow_nan=False))
