"""Aggregate the frozen role-alias study. No private IDs in the frequency archive."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import probe_alias as design, scope_metrics as metrics, scope_review as review

REG = 'b06b1a513a0a6713a335a791abbac263b2ad37c83849fd2a235acf06c6802985'
CODE = {v.value: str(i) for i, v in enumerate(design.base.original.checker.Outcome)}
DECODE = {v: k for k, v in CODE.items()}
CONDITIONS = tuple(a + '.' + b for a, b in product(design.LABELS, design.WORDING))
LANGS = ('zh', 'en')
CELLS = tuple(product('DF', ('DF', 'FD')))
require = review.require


def verify_plan():
    require(design.base.fingerprint(design.plan()) == REG, 'Wrong alias study version')


def anchors():
    """Map each repeated input to its exact transfer key, never a histogram rank."""
    parent = {(policy, message): key for key, policy, message in design.base.grid()}
    result = {}
    for name, policy, message in design.jobs():
        if name.endswith('.original.negative'):
            result[name] = parent[policy, message]
    require(len(result) == len(set(result.values())) == 80, 'Missing parent anchor')
    return result


def orientation(index, lang):
    case = design.base.original.CASES[index]
    final = (lang == 'zh') == (case.axis == 'recipient')
    return 'E' if (index in design.BAN_ONE) == final else 'L'


def score(pattern):
    require(type(pattern) is str and re.fullmatch('[LE][0-8]{4}', pattern), 'Invalid pattern')
    gold = ('local', 'local', 'external', 'external')
    if pattern[0] == 'E':
        gold = gold[::-1]
    values = tuple(DECODE[x] for x in pattern[1:])
    counts, (_, _, low, high) = metrics.square('switch', gold, values)
    counts['first_match'] += int(values == (gold[0], gold[2]) * 2)
    counts['last_match'] += int(values == (gold[2], gold[0]) * 2)
    return counts, (low, high)


def validate(raw, model):
    review.keys(raw, ('registration', 'config', 'template', 'sampled_process_mib',
                      'controls', 'records', 'resources'))
    require(model in design.MODELS and raw['config'] == model and raw['registration'] == REG,
            'Wrong study or model')
    require(type(raw['template']) is str and re.fullmatch('[0-9a-f]{64}', raw['template']),
            'Invalid template digest')
    size = design.base.SIZE if model == 'granite' else 5027783488
    peak = raw['sampled_process_mib']
    require(type(peak) is int and peak * 2**20 >= .75 * size, 'Insufficient sampled allocation')
    stats = raw['resources']
    review.keys(stats, ('samples', 'min_free_mib', 'max_temperature_c', 'pause_ms'))
    # One startup, two warmups, 484 completions, 483 pause checks and one
    # additional pre-pause sample between the controls and the grid.
    require(all(type(n) is int for n in stats.values()) and stats['samples'] == 971
            and stats['min_free_mib'] >= 5120 and 0 <= stats['max_temperature_c'] < 76,
            'Resource checks missing or out of range')
    delayed = []
    for stage, jobs in [('controls', list(design.base.controls())), ('records', design.jobs())]:
        rows = review.sequence(raw[stage], len(jobs))
        for row, (expected, _, _) in zip(rows, jobs):
            key, reply, n, g, ms = review.sequence(row, 5)
            require(key == expected and type(reply) is str and reply in CODE and
                    type(n) is type(g) is int and 0 < n <= 3896 and 0 <= g <= 200 and
                    type(ms) in (float, int) and 0 <= ms < math.inf and round(ms, 3) == ms,
                    'Missing, reordered or malformed measurement')
            if stage == 'controls':
                require(reply in metrics.BINARY, 'Failed control gate')
            delayed.append(ms)
    minimum = sum(max(200, math.ceil(t)) for t in delayed[:-1])
    maximum = sum(max(200, math.ceil(3*t)) for t in delayed[:-1])
    require(minimum <= stats['pause_ms'] <= maximum, 'Inconsistent pause budget')


def effect_bounds(values):
    # Per family: two languages, both alias mappings, one repeated original.
    # Compute in integer quarter-rate units. A binary square has D in {-1,0,1}.
    def total(label, side):
        return sum(values[lang, label + '.negative'][side] for lang in LANGS)
    return tuple(int(total('blue', i) + total('green', i) - 2 * total('original', 1-i))
                 for i in (0, 1))


def transitions(left, right):
    require(len(left) == len(right) == 4, 'Expected paired cells')
    out = Counter()
    for x, y in zip(left, right):
        if x not in metrics.BINARY or y not in metrics.BINARY:
            out['unresolved'] += 1
        else:
            out['same' if x == y else 'to_local' if y == 'local' else 'to_external'] += 1
    return out


def comparisons():
    for label in design.LABELS:
        yield label + '.negative', label + '.exempt'
    for wording in design.WORDING:
        for left, right in [('original', 'blue'), ('original', 'green'), ('blue', 'green')]:
            yield left + '.' + wording, right + '.' + wording


def aggregate(raw, model):
    verify_plan()
    validate(raw, model)
    obs = {k: v for k, v, *_ in raw['records']}
    costs = Counter()
    for _, _, n, g, ms in raw['records']:
        costs.update(prompt=n, generated=g, microseconds=round(ms*1000))
    hist = {c: {l: Counter() for l in LANGS} for c in CONDITIONS}
    changes = defaultdict(Counter)
    families = Counter()
    for i in range(10):
        bounds = {}
        for lang in LANGS:
            items = {}
            for c in CONDITIONS:
                replies = tuple(obs[f'{i}.{lang}.{scope}.{order}.{c}'] for scope, order in CELLS)
                token = orientation(i, lang) + ''.join(CODE[reply] for reply in replies)
                hist[c][lang][token] += 1
                _, bounds[lang, c] = score(token)
                items[c] = replies
            for left, right in comparisons():
                changes[left + ':' + right].update(transitions(items[left], items[right]))
        families[effect_bounds(bounds)] += 1
    return dict(template=raw['template'], controls=[x[1] for x in raw['controls']],
                costs=dict(costs), patterns={c: {l: dict(h) for l, h in langs.items()}
                                            for c, langs in hist.items()},
                changes={pair: dict(counts) for pair, counts in changes.items()},
                family_effect_quarters=[[lo, hi, n] for (lo, hi), n in sorted(families.items())])


def compact(stages):
    require(stages and set(stages) <= set(design.MODELS), 'Expected complete configurations')
    return dict(registration=REG, codes=CODE, models={k: aggregate(v, k) for k, v in stages.items()})


def contrast(tables, left, right):
    a, b = tables[left]['bounds'], tables[right]['bounds']
    return [b[0] - a[1], b[1] - a[0]]


def accounting(tables, wording):
    """Post hoc accounting for a gap change, not additional observations.

    Report count differences on a common scale of 40 squares. The original
    is doubled for arithmetic only; it still comprises 20 observed squares.
    """
    original, blue, green = (tables[name + '.' + wording]['counts'] for name in design.LABELS)
    if any(c['invalid'] for c in (original, blue, green)):
        return None

    def change(key):
        return blue.get(key, 0) + green.get(key, 0) - 2 * original.get(key, 0)

    order = change('pattern:order_only')
    scope = change('pattern:scope_only')
    right, wrong = change('joint_correct'), change('inverted')
    constant = change('pattern:constant')
    other = change('pattern:both_axes') + change('pattern:one_exception')
    require(order == change('first_match') + change('last_match') and scope == right + wrong
            and order + scope + constant + other == 0
            and 2 * (order - scope) == change('order_flip') - change('scope_flip'),
            'Incomplete four-cell accounting')
    return dict(order_only=order, all_correct=right, all_inverted=wrong,
                constant=constant, other=other, gap_numerator=order - right - wrong,
                denominator=40)


def replay_model(data):
    review.keys(data, ('template', 'controls', 'costs', 'patterns', 'changes', 'family_effect_quarters'))
    require(type(data['template']) is str and re.fullmatch('[a-f0-9]{64}', data['template']),
            'Invalid template hash')
    require(all(v in metrics.BINARY for v in review.sequence(data['controls'], 4)), 'Invalid control')
    costs = data['costs']
    review.keys(costs, ('prompt', 'generated', 'microseconds'))
    require(all(type(n) is int and n >= 0 for n in costs.values()) and 480 <= costs['prompt'] <= 480*3896
            and costs['generated'] <= 480*200, 'Invalid costs')
    review.keys(data['patterns'], CONDITIONS)
    tables = {}
    for c, langs in data['patterns'].items():
        review.keys(langs, LANGS)
        counts = Counter()
        lo = hi = 0
        for lang, hist in langs.items():
            require(type(hist) is dict and hist, 'Empty histogram')
            orientation_counts = Counter()
            for token, n in hist.items():
                require(type(n) is int and 1 <= n <= 10, 'Invalid multiplicity')
                tally, (a, b) = score(token)
                orientation_counts[token[0]] += n
                lo += n*a
                hi += n*b
                for k, num in tally.items():
                    counts[k] += n*num
            require(orientation_counts == Counter(orientation(i, lang) for i in range(10)),
                    'Wrong orientation or language margins')
        tables[c] = dict(counts=counts, bounds=[lo/20, hi/20],
                         gap=None if counts['invalid'] else lo/20)
    review.keys(data['changes'], (x + ':' + y for x, y in comparisons()))
    for pair, counts in data['changes'].items():
        require(type(counts) is dict and set(counts) <= {'same','to_local','to_external','unresolved'}
                and all(type(n) is int and n > 0 for n in counts.values()) and sum(counts.values()) == 80,
                'Invalid transitions')
        left, right = (tables[k]['counts'] for k in pair.split(':'))
        missing = counts.get('unresolved', 0)
        require(max(left['invalid'], right['invalid']) <= missing <= left['invalid'] + right['invalid'],
                'Wrong unresolved total')
        for label, to, away in [('local','to_local','to_external'), ('external','to_external','to_local')]:
            x = left['reply:' + label] - counts.get(away, 0)
            y = right['reply:' + label] - counts.get(to, 0)
            require(min(x, y) >= 0 and -(missing-left['invalid']) <= y-x <= missing-right['invalid'],
                    'Transition marginals disagree')
    effects = []
    seen = set()
    for row in review.sequence(data['family_effect_quarters']):
        a, b, n = review.sequence(row, 3)
        require(all(type(x) is int for x in row) and -8 <= a <= b <= 8 and 0 < n <= 10
                and (a,b) not in seen, 'Invalid family contrast')
        effects.extend([(a,b)] * n)
        seen.add((a,b))
    require(len(effects) == 10, 'Incomplete families')
    sums = [sum(column) for column in zip(*effects)]
    for side in (0, 1):
        expected = sum(contrast(tables, 'original.negative', k + '.negative')[side]
                       for k in ('blue', 'green')) / 2
        require(math.isclose(expected, sums[side]/40, abs_tol=1e-12), 'Family/marginal mismatch')
    complete = not any(tables[k + '.negative']['counts']['invalid'] for k in design.LABELS)
    signs = Counter('positive' if a > 0 else 'negative' if b < 0 else 'zero' if a == b == 0
                    else 'unresolved' for a,b in effects)
    primary = dict(bounds=[n/40 for n in sums], estimate=sums[0]/40 if complete else None,
                   signs=dict(signs), leave_one_out=[(sums[0]-max(a for a,_ in effects))/36,
                                                     (sums[1]-min(b for _,b in effects))/36])
    components = {w: accounting(tables, w) for w in design.WORDING}
    if complete:
        require(components['negative']['gap_numerator'] == sums[0], 'Contrast accounting mismatch')
    return dict(tables=tables, primary=primary, accounting=components, changes=data['changes'], costs=costs,
                controls=data['controls'], contrasts={x + ':' + y: contrast(tables, x, y)
                                                       for x, y in comparisons()})


def replay(bundle):
    verify_plan()
    review.keys(bundle, ('registration', 'codes', 'models'))
    models = bundle['models']
    require(bundle['registration'] == REG and bundle['codes'] == CODE and type(models) is dict
            and models and set(models) <= set(design.MODELS), 'Unknown study or codebook')
    return {name: replay_model(models[name]) if name in models else None for name in design.MODELS}


def read_stage(folder):
    require(folder.is_dir() and not (folder/'stopped.json').exists(), 'Stopped or missing stage')
    return json.loads((folder/'complete.json').read_bytes(), object_pairs_hook=review.unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--qwen', type=Path)
    parser.add_argument('--granite', type=Path)
    parser.add_argument('--export', type=Path)
    args = parser.parse_args()
    dirs = {name: getattr(args, name) for name in design.MODELS if getattr(args, name)}
    if bool(dirs) == bool(args.replay) or (args.export and not dirs):
        parser.error('Provide complete stage directories or a frequency archive')
    data = review.read(args.replay) if args.replay else compact({k: read_stage(p) for k,p in dirs.items()})
    report = replay(data)
    if args.export:
        with args.export.open('xb') as f:
            f.write(review.canonical(data) + b'\n')
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()
