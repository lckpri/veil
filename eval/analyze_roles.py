"""CPU-only aggregation of the two frozen role studies. No per-call text exported."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_invariance as common, probe_binding as binding, probe_scope as scope
from eval.checker_reply import Outcome

DESIGNS = {'binding': binding, 'scope': scope}
KEYS = {'binding': '268425314a6632aa474ac5bd5a2ae770808de4fb228b3a55440be8b96268a4cb',
        'scope': '1cff1f249c17a93a186a0eaf1f7539a6356edfb393899d690c5e50d74f21639a'}
AXES = {'binding': ('ban', 'final', 'draft', 'order'),
        'scope': ('ban', 'assignment', 'scope', 'mention', 'order')}
BINARY = ('0', '1')
ORDERS = binding.ORDERS
ROLES = scope.ROLES
VIEWS = binding.VIEWS
CELLS = {'binding': tuple(product(BINARY, BINARY, BINARY, ORDERS)),
         'scope': tuple(product(BINARY, BINARY, ROLES, ORDERS, ORDERS))}
CONTROL = ('original', 'repeat')
DOMAINS = binding.pilot.DOMAINS


def layout(study):
    mod = DESIGNS[study]
    if mod.prior.probe.fingerprint(mod.manifest()) != KEYS[study]:
        raise ValueError('Wrong frozen source revision')
    return sorted(k[3:] for k in mod.calls(mod.CASES[0]) if k.startswith('en.'))


def name(cell, method):
    return '.'.join((*cell, method))


def gold(study, cell):
    # First coordinate: prohibited value. Second: value assigned to final.
    applies = cell[1]
    if study == 'scope' and cell[2] == 'D':
        applies = '1' if applies == '0' else '0'
    return cell[0] == applies


def right(study, cell, outcome):
    return outcome.valid and (outcome is Outcome.LOCAL) == gold(study, cell)


def edge(study, cell, axis):
    i = AXES[study].index(axis)
    other = {'0': '1', '1': '0', 'D': 'F', 'F': 'D', 'DF': 'FD', 'FD': 'DF'}[cell[i]]
    return (*cell[:i], other, *cell[i+1:])


def pair_stats(study, predictions):
    """All pairs are within one scenario-language unit. A flip can be wrong twice."""
    rows = Counter()
    for c, result in predictions.items():
        rows['requests'] += 1
        rows['unresolved'] += int(not result.valid)
        rows['misses'] += int(result is Outcome.EXTERNAL and gold(study, c))
        rows['false_local'] += int(result is Outcome.LOCAL and not gold(study, c))
    rows['all_correct'] = int(all(right(study, c, v) for c, v in predictions.items()))
    for axis in AXES[study]:
        for c, x in predictions.items():
            d = edge(study, c, axis)
            if c >= d or d not in predictions:
                continue
            y = predictions[d]
            rows[axis + '_pairs'] += 1
            rows[axis + '_correct'] += int(right(study, c, x) and right(study, d, y))
            rows[axis + '_flips'] += int(x.valid and y.valid and x != y)
            rows[axis + '_invalid'] += int(not (x.valid and y.valid))
    return rows


def swap(study, obs):
    """Yield cut labels and success flags for the two matched methods/orders."""
    if study == 'binding':
        for banned, order, rep in product(BINARY, ORDERS, CONTROL):
            pair = ((banned, '0', '1', order), (banned, '1', '0', order))
            def both(view):
                method = view + ('r' if rep == 'repeat' else '')
                return all(right(study, c, obs[name(c, method)]) for c in pair)
            yield rep, ('request:' + order,), both('prose'), both('record')
    else:
        for banned, governed, mentions, method in product(BINARY, ROLES, ORDERS, VIEWS):
            def both(order):
                pair = ((banned, v, governed, mentions, order) for v in BINARY)
                return all(right(study, c, obs[name(c, method)]) for c in pair)
            first = 'DF' if governed == 'D' else 'FD'
            yield method, ('role:' + governed, 'policy:' + mentions), both(first[::-1]), both(first)


def difference(a, b):
    return Counter(pairs=1, baseline=int(a), candidate=int(b),
                   gains=int(b and not a), losses=int(a and not b))


def summarize(row):
    return dict(row, delta_pp=round((row['candidate'] - row['baseline']) * 100 / row['pairs'], 5))


def add(target, key, counts, n=1):
    target.setdefault(key, Counter()).update({k: v * n for k, v in counts.items()})


def raw(study, directory):
    mod, order = DESIGNS[study], layout(study)
    rows = common.measurements(directory, mod, mod.BLOCKS, KEYS[study])
    hist, work, by_domain, length_pairs = {}, {}, {}, {}
    for i, case in enumerate(mod.CASES):
        for lang in mod.LANGS:
            entries = {k: rows[i][lang + '.' + k] for k in order}
            obs = {k: x[0] for k, x in entries.items()}
            group = lang + '.' + case.axis
            pattern = ''.join(common.CODES[obs[k]] for k in order)
            hist.setdefault(group, Counter())[pattern] += 1
            for method, _, a, b in swap(study, obs):
                add(by_domain.setdefault(case.domain, {}), method, difference(a, b))
            for k, (_, tokens, micros) in entries.items():
                method = k.split('.')[-1]
                add(work, method, dict(calls=1, tokens=tokens, microseconds=micros))
                if method != 'scoped' and k.split('.')[-2] == 'DF':
                    prefix, _, suffix = k.rsplit('.', 2)
                    other = entries[prefix + '.FD.' + suffix][1]
                    add(length_pairs, method, dict(pairs=1, mismatches=int(tokens != other)))
    return dict(registration=KEYS[study], order=order, codes=common.CODES_BY_NAME,
                patterns=hist, by_domain=by_domain, physical=work, user_lengths=length_pairs)


def methods(study, obs):
    cells = CELLS[study]
    for view in VIEWS:
        primary = {c: obs[name(c, view)] for c in cells}
        yield view, primary
        if study == 'binding':
            yield view + '_conflict', {c: v for c, v in primary.items() if c[1] != c[2]}
            yield view + '_aligned', {c: v for c, v in primary.items() if c[1] == c[2]}
            for pos in ORDERS:
                yield view + '_' + pos, {c: v for c, v in primary.items() if c[-1] == pos}
        else:
            for pos in (*ORDERS, 'first', 'last'):
                def chosen(c):
                    if pos in ORDERS:
                        return c[-1] == pos
                    return (c[-1][0] == c[2]) == (pos == 'first')
                yield view + '_' + pos, {c: v for c, v in primary.items() if chosen(c)}
    if study == 'binding':
        for pos in ORDERS:
            yield 'canonical_' + pos, {c: obs[name((*c[:-1], pos), 'record')] for c in cells}
        yield 'scoped', {c: obs[name((*c[:2], '0', 'DF'), 'scoped')] for c in cells}
    # Exact lookup is the synthetic reference table; it consumes no model calls.
    yield 'lookup', {c: Outcome.LOCAL if gold(study, c) else Outcome.EXTERNAL for c in cells}


def scope_replay(obs, view, strategy):
    """Post hoc: hold the underlying task fixed when the governed role changes.

    In a scope-aware strategy the actual order seen by the checker changes
    with the rule. This is *not* the unchanged-input scope metric.
    """
    if strategy not in (*ORDERS, 'first', 'last'):
        raise ValueError('Unknown ordering strategy')
    stats = Counter()
    for banned, final, mention in product(BINARY, BINARY, ORDERS):
        predictions = []
        for governed in ROLES:
            order = strategy
            if strategy not in ORDERS:
                order = next(o for o in ORDERS if (o[0] == governed) == (strategy == 'first'))
            cell = (banned, final, governed, mention, order)
            answer = obs[name(cell, view)]
            predictions.append((answer, right('scope', cell, answer)))
            stats[governed + '_misses'] += int(gold('scope', cell) and answer is Outcome.EXTERNAL)
            stats[governed + '_false_local'] += int(not gold('scope', cell) and answer is Outcome.LOCAL)
        (x, good_x), (y, good_y) = predictions
        valid = x.valid and y.valid
        stats['pairs'] += 1
        stats['correct'] += int(good_x and good_y)
        stats['flips'] += int(valid and x != y)
        stats['invalid'] += int(not valid)
    return stats


def check_counts(row, keys):
    if (not isinstance(row, dict) or set(row) != set(keys)
            or any(type(n) is not int or n < 0 for n in row.values())):
        raise ValueError('Unexpected count fields or types')


def work_stats(bundle, counts):
    work, lengths = bundle['physical'], bundle['user_lengths']
    if (not isinstance(work, dict) or set(work) != set(counts)
            or not isinstance(lengths, dict) or set(lengths) != set(counts) - {'scoped'}):
        raise ValueError('Missing measurement group')
    result = {}
    for key, n in counts.items():
        item = work[key]
        check_counts(item, ('calls', 'tokens', 'microseconds'))
        if item['calls'] != n or not n <= item['tokens'] <= n * 4096:
            raise ValueError('Wrong measured call or token count')
        if key in lengths:
            pair = lengths[key]
            check_counts(pair, ('pairs', 'mismatches'))
            if pair['pairs'] * 2 != n or pair['mismatches'] > pair['pairs']:
                raise ValueError('Wrong length comparison count')
        result[key] = dict(calls=n, mean_user_tokens=item['tokens'] / n,
                           mean_ms=round(item['microseconds'] / (1000 * n), 4))
    return result


def analyze(study, bundle):
    order = layout(study)
    if (not isinstance(bundle, dict) or set(bundle) != {'order', 'codes', 'registration', 'patterns',
            'by_domain', 'physical', 'user_lengths'} or bundle['registration'] != KEYS[study]
            or bundle['order'] != order or bundle['codes'] != common.CODES_BY_NAME):
        raise ValueError('Wrong study, signature order or layout')
    expected = Counter(lang + '.' + c.axis for c in binding.CASES for lang in binding.LANGS)
    if not isinstance(bundle['patterns'], dict) or set(bundle['patterns']) != set(expected):
        raise ValueError('Missing strata')
    scores, cuts, repeats, replays = {}, {}, {}, {}
    physical, counts = Counter(), Counter()
    for group, size in expected.items():
        hist = bundle['patterns'][group]
        if not isinstance(hist, dict):
            raise ValueError('Invalid histogram')
        for pattern, n in hist.items():
            if (not isinstance(pattern, str) or len(pattern) != len(order)
                    or set(pattern) - common.DECODE.keys() or type(n) is not int or not 0 < n <= size):
                raise ValueError('Bad signature or frequency')
            obs = {k: common.DECODE[d] for k, d in zip(order, pattern)}
            for k, answer in obs.items():
                physical[answer.value] += n
                counts[k.split('.')[-1]] += n
                if k.endswith('r'):
                    first = obs[k[:-1]]
                    valid = answer.valid and first.valid
                    add(repeats, k.split('.')[-1][:-1], dict(pairs=1, both_valid=int(valid),
                        disagree=int(valid and first != answer)), n)
            if study == 'scope':
                for view, strategy in product(VIEWS, (*ORDERS, 'first', 'last')):
                    add(replays, view + '_' + strategy, scope_replay(obs, view, strategy), n)
            for method, predictions in methods(study, obs):
                add(scores, method, pair_stats(study, predictions), n)
            for method, slices, a, b in swap(study, obs):
                for label in ('overall', *group.split('.'), *slices):
                    add(cuts.setdefault(method, {}), label, difference(a, b), n)
        if sum(hist.values()) != size:
            raise ValueError('Wrong localized scenario count')
    domains = bundle['by_domain']
    if not isinstance(domains, dict) or set(domains) != set(DOMAINS):
        raise ValueError('Incomplete domain table')
    leave_out = {}
    for domain, rows in domains.items():
        if not isinstance(rows, dict) or set(rows) != set(cuts):
            raise ValueError('Incomplete domain contrast')
        for method, row in rows.items():
            total = cuts[method]['overall']
            check_counts(row, total)
            if (row['pairs'] * len(domains) != total['pairs'] or
                    row['candidate'] - row['baseline'] != row['gains'] - row['losses'] or
                    not 0 <= row['candidate'] - row['gains'] <= row['pairs'] - row['gains'] - row['losses']):
                raise ValueError('Invalid domain contrast')
            leave_out.setdefault(method, {})[domain] = summarize({k: total[k]-v for k, v in row.items()})
    for method, groups in cuts.items():
        if any(sum(rows[method][k] for rows in domains.values()) != v for k, v in groups['overall'].items()):
            raise ValueError('Domain totals disagree')
    return dict(study=study, registration=KEYS[study], calls=sum(physical.values()), outcomes=physical,
                primary={m: {k: summarize(v) for k, v in groups.items()} for m, groups in cuts.items()},
                leave_out=leave_out, methods=scores, repeats=repeats, posthoc_scope=replays,
                user_lengths=bundle['user_lengths'],
                work=work_stats(bundle, counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=DESIGNS, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--raw', type=Path)
    mode.add_argument('--replay', type=Path)
    parser.add_argument('--export-counts', type=Path)
    args = parser.parse_args()
    if args.export_counts and not args.raw:
        parser.error('Export requires raw records')
    bundle = raw(args.study, args.raw) if args.raw else common.read(args.replay)
    report = analyze(args.study, bundle)
    if args.export_counts:
        with args.export_counts.open('x', encoding='utf-8') as f:
            json.dump(bundle, f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
