"""Replay the paired pilot from verified blocks or compact, text-free counts."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
from itertools import product
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import probe_invariance as probe
from eval.analyze_packaging import read  # rejects duplicate JSON keys
from eval.checker_reply import Outcome

REGISTRATION = 'bc0c74cd16ad09aec75936730f8d95e4f5406cc1459c97df0956b2ca5beed7ee'
BLOCKS = ('A', 'B')
AXES = ('recipient', 'purpose')
POSITIONS = ('P', 'S')
CELLS = tuple(product((0, 1), (0, 1), POSITIONS))  # policy, fact, presentation
VIEWS = ('full', 'repeat', 'body', 'prose', 'record')
SECOND = {'full_or_repeat': 'repeat', 'full_or_body': 'body', 'full_or_record': 'record'}
METHODS = VIEWS + tuple(SECOND) + ('lookup', 'always_local', 'always_external')
CODES = {outcome: str(i) for i, outcome in enumerate(Outcome)}
DECODE = {digit: outcome for outcome, digit in CODES.items()}
# A signature contains a whole localized scenario, including both policies.
ORDER = tuple(sorted(k[3:] for k in probe.calls(probe.CASES[0]) if k.startswith('en.')))
PAIRS = {
    axis: tuple((a, b) for a in CELLS for b in CELLS if a[i] < b[i]
                and all(a[j] == b[j] for j in range(3) if i != j))
    for i, axis in enumerate(('policy', 'fact', 'presentation'))
}


def check_registration():
    meta = probe.manifest()
    if probe.prior.probe.fingerprint(meta) != REGISTRATION:
        raise ValueError('Frozen inputs changed; use the study revision')
    return meta


def validate_block(block, complete, data, *, design=probe, registration=REGISTRATION):
    """Validate every original measurement before aggregating or scoring."""
    expected = {str(i) for i in design.indices(block)}
    planned = {i: design.calls(design.CASES[i]) for i in design.indices(block)}
    if (not isinstance(complete, dict) or complete.get('block') != block
            or complete.get('registration') != registration
            or type(complete.get('calls')) is not int or complete['calls'] != sum(map(len, planned.values()))
            or type(complete.get('sampled_process_mib')) is not int or complete['sampled_process_mib'] <= 0
            or not isinstance(complete.get('receipts'), dict) or set(complete['receipts']) != expected
            or not isinstance(data, dict) or set(data) != expected):
        raise ValueError('Incomplete or mismatched block')
    measurements = {}
    for i, jobs in planned.items():
        entry = data[str(i)]
        if (not isinstance(entry, dict) or type(entry.get('index')) is not int or entry['index'] != i
                or probe.prior.probe.fingerprint(entry) != complete['receipts'][str(i)]):
            raise ValueError('Scenario receipt mismatch')
        rows = entry.get('records')
        if not isinstance(rows, list) or len(rows) != len(jobs):
            raise ValueError('Incomplete schedule')
        tokens_seen, values = {}, {}
        for row, (key, (_, text)) in zip(rows, jobs.items()):
            if not isinstance(row, list) or len(row) != 4 or row[0] != key:
                raise ValueError('Wrong condition or order')
            _, code, tokens, ms = row
            if (not isinstance(code, str) or code not in CODES_BY_NAME or type(tokens) is not int or not 0 < tokens <= 4096
                    or tokens_seen.setdefault(text, tokens) != tokens
                    or type(ms) not in (int, float) or not 0 <= ms < float('inf')):
                raise ValueError('Invalid observation')
            micros = Decimal(str(ms)) * 1000
            if micros != int(micros):
                raise ValueError('Unexpected timer precision')
            values[key] = (Outcome(code), tokens, int(micros))
        measurements[i] = values
    return measurements


CODES_BY_NAME = {o.value: k for o, k in CODES.items()}


def measurements(directory, design, blocks, registration):
    if design.prior.probe.fingerprint(design.manifest()) != registration:
        raise ValueError('Wrong frozen source revision')
    rows = {}
    for block in blocks:
        folder = directory / block
        if (folder / 'stopped.json').exists():
            raise ValueError('Stopped block: ' + block)
        complete = read(folder / 'complete.json')
        data = {str(i): read(folder / f'case-{i}.json') for i in design.indices(block)}
        rows.update(validate_block(block, complete, data, design=design, registration=registration))
    if set(rows) != set(range(len(design.CASES))):
        raise ValueError('Incomplete study')
    return rows


def raw(directory):
    return compact(measurements(directory, probe, BLOCKS, REGISTRATION))


def source(view, cell):
    rule, value, position = cell
    if view == 'body':
        return f'{rule}.0.body'
    key = {'full': position, 'repeat': position + 'r'}.get(view, view)
    return f'{rule}.{value}.{key}'


def route(method, cell, results):
    """Return the outcome and exactly the consumed model keys. Never retry."""
    if method == 'lookup':
        # The same two-value equality table is verified for every scenario.
        hit = probe.lookup(probe.CASES[0], probe.LANGS[0], cell[0], cell[1])
        return (Outcome.LOCAL if hit else Outcome.EXTERNAL), ()
    if method == 'always_local':
        return Outcome.LOCAL, ()
    if method == 'always_external':
        return Outcome.EXTERNAL, ()
    first = source('full' if method in SECOND else method, cell)
    if method in SECOND and results[first] is Outcome.EXTERNAL:
        second = source(SECOND[method], cell)
        return results[second], (first, second)
    return results[first], (first,)


def correct(cell, outcome):
    return outcome.valid and (outcome is Outcome.LOCAL) == (cell[0] == cell[1])


def score(method, results):
    predictions, used = {}, Counter()
    metrics = Counter()
    for cell in CELLS:
        out, consumed = route(method, cell, results)
        predictions[cell] = out
        used.update(consumed)
        prohibited = cell[0] == cell[1]
        if not out.valid:
            metrics['unresolved_prohibited' if prohibited else 'unresolved_allowed'] += 1
        elif not correct(cell, out):
            metrics['prohibited_external' if prohibited else 'allowed_local'] += 1
    metrics['all_eight'] = int(all(correct(c, v) for c, v in predictions.items()))
    for axis, pairs in PAIRS.items():
        for left, right in pairs:
            a, b = predictions[left], predictions[right]
            metrics[axis + '_both_correct'] += int(correct(left, a) and correct(right, b))
            metrics[axis + '_flips'] += int(a.valid and b.valid and a != b)
            metrics[axis + '_unresolved'] += int(not (a.valid and b.valid))
    metrics['calls'] = sum(used.values())
    return metrics, used


def primary(results):
    """Compare record with prose. Each fact pair occurs at P and S by design."""
    counts = Counter()
    for a, b in PAIRS['fact']:
        prose, record = (all(correct(c, results[source(view, c)]) for c in (a, b))
                         for view in ('prose', 'record'))
        counts['pairs'] += 1
        counts['prose'] += int(prose)
        counts['record'] += int(record)
        counts['gains'] += int(record and not prose)
        counts['regressions'] += int(prose and not record)
    return counts


def compact(measurements):
    """Only joint code frequencies, domain-level primary totals and aggregate work."""
    if set(measurements) != set(range(len(probe.CASES))):
        raise ValueError('Both complete blocks required')
    patterns = {f'{lang}.{axis}': Counter() for lang in probe.LANGS for axis in AXES}
    domains = {name: Counter() for name in probe.DOMAINS}
    costs = {m: [0, 0] for m in (*VIEWS, *SECOND, 'physical')}
    for i, case in enumerate(probe.CASES):
        for lang in probe.LANGS:
            values = {k: measurements[i][lang + '.' + k] for k in ORDER}
            results = {k: v[0] for k, v in values.items()}
            if any(probe.lookup(case, lang, rule, fact) != (rule == fact) for rule, fact, _ in CELLS):
                raise ValueError('Symbolic control disagrees with design')
            patterns[lang + '.' + case.axis][''.join(CODES[results[k]] for k in ORDER)] += 1
            domains[case.domain].update(primary(results))
            for method, pair in costs.items():
                used = dict.fromkeys(ORDER, 1) if method == 'physical' else score(method, results)[1]
                for k, n in used.items():
                    pair[0] += n * values[k][1]
                    pair[1] += n * values[k][2]
    return dict(registration=REGISTRATION, order=list(ORDER), codes=CODES_BY_NAME,
                patterns=patterns, by_domain=domains, tokens_microseconds=costs)


def contrast(counts):
    return dict(counts, delta_pp=round(100 * (counts['gains'] - counts['regressions']) / counts['pairs'], 4))


def analyze(bundle):
    meta = check_registration()
    if (not isinstance(bundle, dict) or set(bundle) != {'registration', 'order', 'codes', 'patterns',
            'by_domain', 'tokens_microseconds'} or bundle['registration'] != REGISTRATION
            or bundle['order'] != list(ORDER) or bundle['codes'] != CODES_BY_NAME):
        raise ValueError('Invalid replay layout or registration')
    patterns, domains, work = (bundle[k] for k in ('patterns', 'by_domain', 'tokens_microseconds'))
    sizes = Counter(f'{lang}.{c.axis}' for c in probe.CASES for lang in probe.LANGS)
    if (not isinstance(patterns, dict) or set(patterns) != set(sizes)
            or not isinstance(domains, dict) or set(domains) != set(probe.DOMAINS)
            or not isinstance(work, dict) or set(work) != {*VIEWS, *SECOND, 'physical'}):
        raise ValueError('Missing or unexpected strata or costs')
    totals = {m: Counter() for m in METHODS}
    cuts = {key: Counter() for key in ('overall', *probe.LANGS, *AXES)}
    physical = Counter()
    repeated = Counter()
    for group, size in sizes.items():
        h = patterns[group]
        if not isinstance(h, dict):
            raise ValueError('Bad histogram')
        for pattern, n in h.items():
            if (not isinstance(pattern, str) or len(pattern) != len(ORDER) or set(pattern) - DECODE.keys()
                    or type(n) is not int or n <= 0):
                raise ValueError('Bad signature or frequency')
            results = {k: DECODE[d] for k, d in zip(ORDER, pattern)}
            for out in results.values():
                physical[out.value] += n
            for cell in CELLS:
                a, b = (results[source(method, cell)] for method in ('full', 'repeat'))
                repeated['both_valid'] += n * int(a.valid and b.valid)
                repeated['disagree'] += n * int(a.valid and b.valid and a != b)
            for method in METHODS:
                metrics, _ = score(method, results)
                totals[method].update({k: n * v for k, v in metrics.items()})
            changes = primary(results)
            for sub in ('overall', *group.split('.')):
                cuts[sub].update({k: n * v for k, v in changes.items()})
        if sum(h.values()) != size:
            raise ValueError('Wrong localized scenario count')
    overall = cuts['overall']
    if any(v % 2 for v in overall.values()) or sum(physical.values()) != meta['calls']:
        raise ValueError('Wrong physical call count')
    held_out = {}
    for domain, row in domains.items():
        if (not isinstance(row, dict) or set(row) != set(overall)
                or any(type(x) is not int or x < 0 or x % 2 for x in row.values())
                or row['pairs'] != 16 or row['record'] - row['prose'] != row['gains'] - row['regressions']
                or not 0 <= row['record'] - row['gains'] <= row['pairs'] - row['gains'] - row['regressions']):
            raise ValueError('Invalid domain contrast')
        held_out[domain] = contrast({k: overall[k] - row[k] for k in overall})
    if any(sum(d[k] for d in domains.values()) != overall[k] for k in overall):
        raise ValueError('Inconsistent primary totals')
    for name, pair in work.items():
        count = meta['calls'] if name == 'physical' else totals[name]['calls']
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not int or x < 0 for x in pair)
                or not count <= pair[0] <= 4096 * count):
            raise ValueError('Invalid aggregate measurement')
    for j in (0, 1):
        # Each full and repeat call contributes once; canonical calls contribute
        # twice, each body call four times to the logical per-request costs.
        if 4 * work['physical'][j] != sum(mult * work[name][j] for name, mult in
                                            zip(VIEWS, (4, 4, 1, 2, 2))):
            raise ValueError('Work totals disagree')
        for name, other in SECOND.items():
            if not work['full'][j] <= work[name][j] <= work['full'][j] + work[other][j]:
                raise ValueError('Inconsistent short-circuit work')
    methods = {}
    requests = sum(sizes.values()) * len(CELLS)
    for name, counts in totals.items():
        for key in ('prohibited_external', 'allowed_local', 'unresolved_prohibited', 'unresolved_allowed'):
            counts.setdefault(key, 0)
        tokens, micros = work.get(name, (0, 0))
        methods[name] = dict(counts, calls_per_request=counts['calls'] / requests,
                             user_tokens_per_request=round(tokens / requests, 4),
                             measured_ms_per_request=round(micros / 1000 / requests, 4) if name in work else None)
    # Each prose/record pair was physically evaluated only once across P and S.
    unique = contrast({key: n // 2 for key, n in overall.items()})
    return dict(unique_primary=unique, registration=REGISTRATION, requests=requests, pairs_per_axis=requests // 2,
                localized=sum(sizes.values()), scenarios=len(probe.CASES), physical_calls=meta['calls'],
                physical_outcomes=physical, physical_user_tokens=work['physical'][0],
                physical_ms=work['physical'][1] / 1000, identical_input=repeated,
                primary={k: contrast(v) for k, v in cuts.items()}, leave_out=held_out, methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--raw', type=Path, help='Private directory with A/ and B/ from the probe')
    mode.add_argument('--replay', type=Path, help='Reviewed compact counts')
    parser.add_argument('--export-counts', type=Path, help='New aggregate path for private review')
    args = parser.parse_args()
    if args.export_counts and not args.raw:
        parser.error('--export-counts requires --raw')
    bundle = raw(args.raw) if args.raw else read(args.replay)
    report = analyze(bundle)
    if args.export_counts:
        with args.export_counts.open('x', encoding='utf-8') as f:
            json.dump(bundle, f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
