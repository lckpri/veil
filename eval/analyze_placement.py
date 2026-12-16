"""CPU-only, document-paired analysis of the frozen format placement experiment."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import probe_placement as probe  # noqa: E402
from eval.analyze_packaging import GROUPS, paired, read  # noqa: E402

# SHA-256 of the canonical pre-inference manifest, not of the results.
REGISTRATION = '812335a3070ccf1b8ad146a589c7298eb1b1170e331eb6f31c400b2a3afb195d'
DRAWS = 10000
SEED = 20261217
# Signed contrasts are always the error in the first cell minus the second.
PAIRS = {
    'main': ('1SJ', '1SC'),
    'replicate': ('1SJr', '1SCr'),
    'json_vs_none': ('1SJ', '1--'),
    'control_vs_none': ('1SC', '1--'),
    'move_json_to_end': ('1SJ', '1PJ'),
    'move_control_to_end': ('1SC', '1PC'),
    'before': ('1PJ', '1PC'),
    'no_inline_end': ('0SJ', '0SC'),
    'no_inline_before': ('0PJ', '0PC'),
    'repeat_json': ('1SJr', '1SJ'),
    'repeat_control': ('1SCr', '1SC'),
}


def designs(manifest):
    """Verify inputs independently of any saved decisions. No GGUF needed."""
    if probe.prior.probe.fingerprint(manifest) != REGISTRATION:
        raise ValueError('Unexpected placement registration')
    # Compare the full source snapshot, including policy and data files whose
    # changes might leave the selected user messages byte-for-byte identical.
    for name, digest in manifest['files'].items():
        path = ROOT / name
        if not path.is_file() or probe.prior.bench.digest(path) != digest:
            raise ValueError(f'Frozen file changed: {name}; use the study revision')
    result = {}
    for i, remaining in enumerate((False, True)):
        meta, cases, _, _, orders = probe.design(remaining)
        if meta != manifest['designs'][i]:
            raise ValueError('Frozen design changed; use the study revision')
        result[i] = (meta, cases, orders)
    return result


def compact_block(data, plan, size, manifest):
    """Validate the original file and export only label-wise pattern frequencies."""
    meta, cases, orders = plan
    tag = meta['cohort'] + '-' + size
    expected = dict(meta, **manifest['length_checks'][tag], size=size, errors=0,
                    weight_sha256=manifest['weights'][size], llama_cpp_python=manifest['runtime'],
                    order_verified=meta['calls'])
    if not isinstance(data, dict):
        raise ValueError('Invalid block')
    for key, value in expected.items():
        if type(data.get(key)) is not type(value) or data[key] != value:
            raise ValueError('Missing or mismatched field: ' + key)
    rows = data.get('records')
    if not isinstance(rows, list) or len(rows) != len(cases):
        raise ValueError('Incomplete block')
    counts = {name: Counter() for name in GROUPS}
    for index, (case, row, order) in enumerate(zip(cases, rows, orders)):
        if (not isinstance(row, dict) or type(row.get('position')) is not int
                or row['position'] != index or row.get('order') != order):
            raise ValueError('Unexpected document or condition order')
        local, seconds = row.get('local'), row.get('seconds')
        for values in (local, seconds):
            if not isinstance(values, dict) or set(values) != set(probe.KEYS):
                raise ValueError('Incomplete conditions or repeats')
        if any(type(v) is not bool for v in local.values()):
            raise ValueError('Non-boolean decision')
        if any(type(v) not in (float, int) or not 0 <= v < math.inf for v in seconds.values()):
            raise ValueError('Invalid timing')
        pattern = ''.join('1' if local[k] else '0' for k in probe.KEYS)
        counts['prohibited_external' if case['violates'] else 'allowed_local'][pattern] += 1
    return counts


# Post-run receipts, separate from the pre-inference registration. This is an
# archive of one interrupted run, not permission to omit a block in a new run.
ARCHIVE_SHA256 = 'a54ad9c62f91b2c20dd2e53c7ac082e1c909f7f1747e6f11b48e762b6f69982e'
RECEIPTS = {
    'initial-4B': '893e9648f7c03485c17904aa459d154e82b4b211b460438a686088c45ff038d2',
    'initial-8B': '6d9baa10f4b724c54a9f60f7830cbf41cb6c0959b819f1e40721c8594a27975b',
    'remaining-4B': '0f1660f24d35970228f6462ca16e5c84217e1ca8d8190c04800812ea878ee207',
    'remaining-8B': 'fd083e10c315297331d0eddf9624bdb2d2c30eb2cf85ebd4b95628f138d28416',
}


def stop_receipt(manifest, plans, stop):
    """Reconstruct the final stop from safe fields; never export raw exceptions."""
    i, size = manifest['jobs'][-1]
    meta, _, orders = plans[i]
    tag = meta['cohort'] + '-' + size
    if (not isinstance(stop, dict) or set(stop) != {'block', 'completed_calls', 'condition', 'error_type'}
            or stop['block'] != tag or type(stop['completed_calls']) is not int
            or not 0 <= stop['completed_calls'] < meta['calls']):
        raise ValueError('Invalid stop receipt')
    pos, slot = divmod(stop['completed_calls'], len(probe.KEYS))
    receipt = dict(meta, **manifest['length_checks'][tag], size=size, position=pos,
                   weight_sha256=manifest['weights'][size], llama_cpp_python=manifest['runtime'],
                   completed_calls=stop['completed_calls'], condition=orders[pos][slot],
                   error_type=stop['error_type'])
    if (receipt['condition'] != stop['condition']
            or probe.prior.probe.fingerprint(receipt) != RECEIPTS[tag]):
        raise ValueError('Unrecognized stop receipt')
    return tag


def compact(directory, manifest, *, observed_stop=False):
    plans = designs(manifest)
    blocks = {}
    bundle = {'manifest': manifest, 'counts': blocks}
    for i, size in manifest['jobs']:
        tag = plans[i][0]['cohort'] + '-' + size
        source = directory / tag
        stopped, complete = source / 'stopped.json', source / 'complete.json'
        if stopped.exists() and (not observed_stop or complete.exists()):
            raise ValueError('Stopped block: ' + tag)
        path = stopped if stopped.exists() else complete
        if not path.is_file():
            raise ValueError('Missing complete block: ' + tag)
        data = read(path)
        if observed_stop and probe.prior.probe.fingerprint(data) != RECEIPTS[tag]:
            raise ValueError('Not the recorded interrupted run: ' + tag)
        if path == stopped:
            stop = {k: data[k] for k in ('completed_calls', 'condition', 'error_type')}
            bundle['stopped'] = dict(stop, block=tag)
            stop_receipt(manifest, plans, bundle['stopped'])
        else:
            blocks[tag] = compact_block(data, plans[i], size, manifest)
    if observed_stop and 'stopped' not in bundle:
        raise ValueError('Missing recorded stop')
    return bundle


def error_rows(counts, truth, n):
    """Canonical order within one label and cohort. Bit 1 always means local."""
    if not isinstance(counts, dict) or type(truth) is not bool or type(n) is not int or n <= 0:
        raise ValueError('Expected a histogram, boolean label and positive document count')
    for bits, count in counts.items():
        if (not isinstance(bits, str) or len(bits) != len(probe.KEYS) or set(bits) - {'0', '1'}
                or type(count) is not int or count <= 0):
            raise ValueError('Invalid pattern or frequency')
    if sum(counts.values()) != n:
        raise ValueError('Histogram does not match cohort label count')
    rows = []
    for bits in sorted(counts):
        errors = {key: (bit == '1') != truth for key, bit in zip(probe.KEYS, bits)}
        rows.extend([errors] * counts[bits])
    return rows


def _contrasts(row):
    values = {name: row[left] - row[right] for name, (left, right) in PAIRS.items()}
    values['position_interaction'] = values['main'] - values['before']
    values['inline_interaction'] = values['main'] - values['no_inline_end']
    values['both_measures_mean'] = (values['main'] + values['replicate']) / 2
    return values


def repeat_profile(rows):
    """Post hoc: keep every document, separating repeat-unstable outcomes."""
    outcomes = dict(both_correct=0, both_wrong=0, persistent_added=0,
                    persistent_removed=0, any_repeat_disagreement=0)
    for row in rows:
        j, c = row['1SJ'], row['1SC']
        if j != row['1SJr'] or c != row['1SCr']:
            outcomes['any_repeat_disagreement'] += 1
        elif j == c:
            outcomes['both_wrong' if j else 'both_correct'] += 1
        else:
            outcomes['persistent_added' if j else 'persistent_removed'] += 1
    return outcomes


def summarize(strata, *, draws=DRAWS):
    """Resample whole documents once per draw, preserving separate cohort sizes."""
    if not strata or any(not s for s in strata) or type(draws) is not int or draws <= 0:
        raise ValueError('Expected nonempty strata and positive integer draws')
    rows = [row for stratum in strata for row in stratum]
    n = len(rows)
    blocks, start = [], 0
    for s in strata:
        blocks.append(range(start, start + len(s)))
        start += len(s)
    deltas = [_contrasts(row) for row in rows]
    values = {key: [d[key] for d in deltas] for key in deltas[0]}
    samples = {key: [] for key in values}
    rng = random.Random(SEED)
    for _ in range(draws):
        indices = [i for block in blocks for i in rng.choices(block, k=len(block))]
        for key, vector in values.items():
            samples[key].append(sum(vector[i] for i in indices) * 100 / n)
    effects = {}
    for name, vector in values.items():
        ordered = sorted(samples[name])
        effects[name] = {
            'pp': round(sum(vector) * 100 / n, 6),
            'ci95_pp': [round(ordered[math.ceil(q * draws) - 1], 6) for q in (.025, .975)],
        }
        if name in PAIRS:
            # paired() takes source, destination: reverse the signed contrast.
            left, right = PAIRS[name]
            effects[name].update(paired(rows, right, left))
    main = effects['main']
    discordant = main['disagree']
    k = min(main['errors_added'], main['errors_removed'])
    main['mcnemar_exact_p'] = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(k + 1)) / 2**discordant)
    # Post hoc: stable proposals need not be correct. Exclude the two repeats
    # so that each of the ten distinct presentations contributes once.
    wrong = [sum(row[k] for k in probe.CELLS) for row in rows]
    stable = {'all_correct': wrong.count(0), 'all_wrong': wrong.count(len(probe.CELLS)),
              'variable': sum(0 < count < len(probe.CELLS) for count in wrong)}
    return {'documents': n, 'cohort_sizes': list(map(len, strata)),
            'errors': {key: sum(r[key] for r in rows) for key in probe.KEYS},
            'effects': effects, 'ten_settings': stable, 'repeat_profile': repeat_profile(rows)}


def analyze(bundle, *, draws=DRAWS):
    if not isinstance(bundle, dict) or set(bundle) not in (
            {'manifest', 'counts'}, {'manifest', 'counts', 'stopped'}):
        raise ValueError('Expected a placement replay bundle')
    m, counts = bundle['manifest'], bundle['counts']
    plans = designs(m)
    jobs = {plans[i][0]['cohort'] + '-' + size: (i, size) for i, size in m['jobs']}
    stopped = stop_receipt(m, plans, bundle['stopped']) if 'stopped' in bundle else None
    if not isinstance(counts, dict) or set(counts) != set(jobs) - {stopped}:
        raise ValueError('Missing or unexpected block')
    if stopped and probe.prior.probe.fingerprint(bundle) != ARCHIVE_SHA256:
        raise ValueError('Counts do not match the archived interrupted run')

    # Validate all groups before doing any resampling. No partial document
    # vectors, duplicate cohorts or substitute data from a different study.
    rows = {}
    for tag, block in counts.items():
        if not isinstance(block, dict) or set(block) != set(GROUPS):
            raise ValueError('Invalid label groups')
        cases = plans[jobs[tag][0]][1]
        for group, truth in GROUPS.items():
            n = sum(c['violates'] is truth for c in cases)
            rows[tag, group] = error_rows(block[group], truth, n)

    models = {}
    for size in probe.prior.WEIGHTS:
        models[size] = {}
        for group in GROUPS:
            strata = {meta['cohort']: rows.get((meta['cohort'] + '-' + size, group))
                      for meta, _, _ in plans.values()}
            results = {name: summarize([s], draws=draws) if s else None for name, s in strata.items()}
            results['pooled'] = summarize(list(strata.values()), draws=draws) if all(strata.values()) else None
            models[size][group] = results

    calls = {tag: plans[i][0]['calls'] for tag, (i, _) in jobs.items()}
    return {'models': models, 'calls': sum(calls[tag] for tag in counts),
            'planned_calls': sum(calls.values()), 'status': 'interrupted' if stopped else 'complete',
            'stopped': bundle.get('stopped'), 'pooled_8B_available': stopped is None,
            'seed': SEED, 'draws': draws, 'registration': REGISTRATION,
            'sign': 'positive means more errors, in percentage points',
            'paired': {k: f'{right} to {left}' for k, (left, right) in PAIRS.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--replay', type=Path, help='Reviewed joint decision frequencies')
    choice.add_argument('--raw', type=Path, help='Private directory with one subdirectory per planned block')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--recorded-stop', action='store_true',
                        help='Only for the archived interrupted run; check all four receipt hashes')
    parser.add_argument('--export-counts', type=Path, help='Create a new aggregate file for review')
    args = parser.parse_args()
    if args.raw:
        if not args.manifest:
            parser.error('--raw requires the frozen --manifest')
        bundle = compact(args.raw, read(args.manifest), observed_stop=args.recorded_stop)
    else:
        if args.manifest or args.export_counts or args.recorded_stop:
            parser.error('--manifest, --export-counts and --recorded-stop require --raw')
        bundle = read(args.replay)
    results = analyze(bundle, draws=DRAWS)
    if args.export_counts:
        with args.export_counts.open('x', encoding='utf-8') as f:
            json.dump(bundle, f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
