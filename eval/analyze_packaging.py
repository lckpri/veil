"""CPU-only analysis of one verified 2³ packaging experiment block.

Use the document as the unit; a control is never a second document. The public
replay format is an unordered histogram of joint decisions, with no row IDs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import probe_packaging as probe  # noqa: E402
from eval.uncertainty import clopper_pearson  # noqa: E402

DRAWS = 10000
SEED = 20261216
GROUPS = {'prohibited_external': True, 'allowed_local': False}
PAIRS = (('000', '111'), ('000', '000r'), ('111', '111r'), ('000r', '111r'), ('111', '110'))
# Post hoc, cost-matched second checks. Each OR policy keeps the first decision
# when it is local and requests another check only for external candidates.
POLICIES = ('111', '110', '000', '111+111r', '111+110', '111+000')


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return obj


def read(path):
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique)


def _check_metadata(data):
    if not isinstance(data, dict) or data.get('cohort') not in ('initial', 'remaining'):
        raise ValueError('Missing or unknown cohort')
    meta, cases, _, _, orders = probe.design(data['cohort'] == 'remaining')
    for key, expected in meta.items():
        if type(data.get(key)) is not type(expected) or data[key] != expected:
            raise ValueError('Frozen input or implementation mismatch: ' + key)
    size = data.get('size')
    if not isinstance(size, str) or size not in probe.WEIGHTS or data.get('weight_sha256') != probe.WEIGHTS[size]:
        raise ValueError('Model mismatch')
    # Never copy arbitrary environment strings into the public histogram.
    runtime = data.get('llama_cpp_python')
    if not isinstance(runtime, str) or not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', runtime):
        raise ValueError('Missing or invalid inference runtime version')
    for key, expected in (('errors', 0), ('order_verified', meta['calls'])):
        if type(data.get(key)) is not int or data[key] != expected:
            raise ValueError('Failed or incomplete block')
    return meta, cases, orders


def compact(data):
    """Check all original rows before stripping positions, timings and execution order."""
    meta, cases, orders = _check_metadata(data)
    records = data.get('records')
    if not isinstance(records, list) or len(records) != len(cases):
        raise ValueError('Incomplete document vector')
    hist = {key: Counter() for key in GROUPS}
    for i, (record, case, order) in enumerate(zip(records, cases, orders)):
        if (not isinstance(record, dict) or type(record.get('position')) is not int
                or record['position'] != i or record.get('order') != order):
            raise ValueError('Position or execution order mismatch')
        local, seconds = record.get('local'), record.get('seconds')
        if any(not isinstance(values, dict) or set(values) != set(probe.KEYS) for values in (local, seconds)):
            raise ValueError('Incomplete cell or control')
        if any(type(v) is not bool for v in local.values()):
            raise ValueError('Expected boolean decisions')
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in seconds.values()):
            raise ValueError('Invalid duration')
        bits = ''.join('1' if local[k] else '0' for k in probe.KEYS)
        hist['prohibited_external' if case['violates'] else 'allowed_local'][bits] += 1
    # Whitelist; do not propagate arbitrary metadata, logs or free-text fields.
    return dict(meta, size=data['size'], weight_sha256=data['weight_sha256'],
                llama_cpp_python=data['llama_cpp_python'], errors=0,
                order_verified=meta['calls'], patterns=hist)


def paired(rows, a, b):
    """Each row maps condition to error, not to local routing."""
    fixed = sum(row[a] and not row[b] for row in rows)
    added = sum(not row[a] and row[b] for row in rows)
    return {'errors_removed': fixed, 'errors_added': added, 'disagree': fixed + added}


def contrast(row, axes):
    """Average paired finite difference across all other factor settings."""
    total = 0
    for key in probe.CELLS:
        sign = (-1) ** sum(key[i] == '0' for i in axes)
        total += sign * row[key]
    return total / 2 ** (len(probe.FACTORS) - len(axes))


def _check_patterns(patterns, n):
    if type(n) is not int or n <= 0 or not isinstance(patterns, dict):
        raise ValueError('Invalid histogram size')
    for bits, count in patterns.items():
        if (not isinstance(bits, str) or len(bits) != len(probe.KEYS) or set(bits) - {'0', '1'}
                or type(count) is not int or count <= 0):
            raise ValueError('Invalid decision pattern')
    if sum(patterns.values()) != n:
        raise ValueError('Histogram does not match cohort labels')


def group_stats(patterns, truth, n, draws=DRAWS, seed=SEED):
    if type(draws) is not int or draws < 1:
        raise ValueError('Expected a positive integer number of bootstrap draws')
    _check_patterns(patterns, n)
    # Canonical order gives bit-identical resamples from raw and aggregate input.
    rows = []
    for bits in sorted(patterns):
        row = {key: (bit == '1') != truth for key, bit in zip(probe.KEYS, bits)}
        rows.extend([row] * patterns[bits])
    errors = {key: sum(r[key] for r in rows) for key in probe.KEYS}
    flip = {f'{a}_to_{b}': paired(rows, a, b) for a, b in PAIRS}
    # Full versus body is compared to both exact-input controls. These are
    # observations of discordance, not independent estimates across calls.
    for counts in flip.values():
        counts['binomial_reference_95'] = clopper_pearson(counts['disagree'], n)
    effects = {}
    for degree in range(1, 4):
        for axes in combinations(range(3), degree):
            name = ':'.join(probe.FACTORS[i] for i in axes)
            effects[name] = [contrast(r, axes) for r in rows]
    rng = random.Random(seed)
    samples = {name: [] for name in effects}
    for _ in range(draws):
        indices = rng.choices(range(n), k=n)
        for name, values in effects.items():
            samples[name].append(sum(values[i] for i in indices) * 100 / n)
    estimates = {}
    for name, values in effects.items():
        ordered = sorted(samples[name])
        estimates[name] = {
            'pp': round(sum(values) * 100 / n, 6),
            'ci95_pp': [round(ordered[math.ceil(q * draws) - 1], 6) for q in (.025, .975)],
        }
    return {'documents': n, 'errors': errors, 'paired': flip, 'effects': estimates,
            'changed_across_eight': sum(len({r[k] for k in probe.CELLS}) > 1 for r in rows)}


def analyze(data, *, draws=DRAWS):
    _, cases, _ = _check_metadata(data)
    hist = data.get('patterns')
    if not isinstance(hist, dict) or set(hist) != set(GROUPS):
        raise ValueError('Missing outcome group')
    result = {'cohort': data['cohort'], 'size': data['size'], 'calls': data['calls'],
              'draws': draws, 'seed': SEED, 'unit': 'document within cohort and label',
              'sign': 'positive means more errors; percentage points'}
    for group, truth in GROUPS.items():
        n = sum(c['violates'] is truth for c in cases)
        result[group] = group_stats(hist[group], truth, n, draws)
    return result


def study(directory):
    """Replay the six policy comparisons on the same two complete cohorts."""
    result = {}
    runtimes = set()
    for size in probe.WEIGHTS:
        totals = {name: {'calls': 0, 'prohibited_external': 0, 'allowed_local': 0}
                  for name in POLICIES}
        result[size] = {'prohibited': 0, 'allowed': 0, 'policies': totals}
        for cohort in ('initial', 'remaining'):
            data = read(directory / f'{cohort}-{size}.json')
            _, cases, _ = _check_metadata(data)
            if data['cohort'] != cohort or data['size'] != size:
                raise ValueError('Block does not match filename')
            runtimes.add(data['llama_cpp_python'])
            patterns = data.get('patterns')
            if not isinstance(patterns, dict) or set(patterns) != set(GROUPS):
                raise ValueError('Missing outcome group')
            for group, truth in GROUPS.items():
                n = sum(case['violates'] is truth for case in cases)
                _check_patterns(patterns[group], n)
                result[size]['prohibited' if truth else 'allowed'] += n
                for bits, count in patterns[group].items():
                    local = dict(zip(probe.KEYS, (bit == '1' for bit in bits)))
                    for policy, counts in totals.items():
                        first, _, second = policy.partition('+')
                        keep_local = local[first]
                        counts['calls'] += count
                        if second and not keep_local:
                            counts['calls'] += count
                            keep_local = local[second]
                        if keep_local != truth:
                            counts[group] += count
    if len(runtimes) != 1:
        raise ValueError('Cannot combine different inference runtimes')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--report', type=Path, help='One complete.json from probe_packaging.py')
    mode.add_argument('--replay', type=Path, help='One reviewed joint decision histogram')
    mode.add_argument('--study', type=Path, help='Folder containing all four joint decision histograms')
    parser.add_argument('--export-counts', type=Path, help='Write a new compact file for review')
    args = parser.parse_args()
    if args.export_counts and not args.report:
        parser.error('--export-counts requires --report')
    if args.study:
        print(json.dumps(study(args.study), sort_keys=True, indent=2, allow_nan=False))
        return
    data = compact(read(args.report)) if args.report else read(args.replay)
    result = analyze(data)
    if args.export_counts:
        with args.export_counts.open('x', encoding='utf-8') as f:
            json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
            f.write('\n')
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
