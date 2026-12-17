"""Replay matched design margins, not cross-model case pairs, on ten old sources."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import probe_transfer as probe, scope_metrics as metrics, scope_review as review

REG = '07103041dfac795e09328b18cfec20434f2bf30ad05cb03d6e4bd1e460fec3ba'
QWEN = '0e8d5a302b723f9d149d076ae9ac1b1ddf61f830e655c83e241c0deca22a4866'
GROUPS = tuple(f'{lang}.{axis}' for lang, axis in product(('zh', 'en'), ('purpose', 'recipient')))
VIEWS = ('prose', 'record')
CODE = {v.value: str(i) for i, v in enumerate(probe.original.checker.Outcome)}
DECODE = {v: k for k, v in CODE.items()}
require = review.require


def protocol():
    require(probe.fingerprint(probe.plan()) == REG, 'Unexpected feasibility registration')
    path = probe.ROOT / 'docs' / 'results' / 'scope_counts.json'
    data = path.read_bytes()
    require(sha256(data).hexdigest() == QWEN, 'Unexpected reference archive')
    legacy = json.loads(data, object_pairs_hook=review.unique)
    require(legacy['codes'] == CODE and legacy['registration'] == probe.SOURCE,
            'Wrong original study or codebook')
    review.keys(legacy['patterns'], GROUPS)
    return legacy


def coordinates(key):
    ban, final, scope, mention, order, view = key.split('.')
    # Policy major, then request order, as in scope_metrics.square.
    pos = 2 * ('D', 'F').index(scope) + ('DF', 'FD').index(order)
    return (view, ban, final, mention), pos


def in_panel(language, axis, key, panel):
    # 00 is exactly the frozen subset. In the historical reference only,
    # complement either selection bit without changing the scored coordinates.
    if panel == '00':
        return probe.selected(language, axis, key)
    ban, final, scope, mention, order, view = key.split('.')
    if panel[0] == '1':
        final = '1' if final == '0' else '0'
    if panel[1] == '1':
        mention = mention[::-1]
    return probe.selected(language, axis, '.'.join((ban, final, scope, mention, order, view)))


def add(hist, group, decisions, panel='00'):
    language, axis = group.split('.')
    grouped = defaultdict(dict)
    for key, value in decisions.items():
        if in_panel(language, axis, key, panel):
            square, pos = coordinates(key)
            require(pos not in grouped[square] and value in DECODE, 'Duplicate cell or unknown outcome')
            grouped[square][pos] = value
    require(len(grouped) == 4, 'Incomplete condition set')
    for (view, ban, final, mention), positions in grouped.items():
        require(set(positions) == set(range(4)), 'Incomplete four-cell block')
        # Standardize to correctness-relative orientation: local on D is the
        # first two cells iff the banned value differs from the final value.
        gold = 'L' if ban != final else 'E'
        hist[group][view][gold + ''.join(positions[i] for i in range(4))] += 1


def blank():
    return {g: {v: Counter() for v in VIEWS} for g in GROUPS}


def histogram(counters):
    # Keep the same plain JSON object types before and after serialization.
    return {g: {v: dict(freq) for v, freq in views.items()} for g, views in counters.items()}


def reference(panel='00'):
    require(panel in ('00', '01', '10', '11'), 'Unknown reference panel')
    data = protocol()
    hist = blank()
    for group, patterns in data['patterns'].items():
        for bits, multiplicity in patterns.items():
            require(len(bits) == len(data['order']) == 64, 'Malformed reference row')
            for _ in range(multiplicity):
                add(hist, group, dict(zip(data['order'], bits)), panel)
    return histogram(hist)


def receipt(raw, stage):
    review.keys(raw, ('registration', 'stage', 'template', 'rendered', 'sampled_process_mib', 'records'))
    require(raw['registration'] == REG and raw['stage'] == stage, 'Wrong registration or stage')
    for field in ('template', 'rendered'):
        require(type(raw[field]) is str and re.fullmatch('[a-f0-9]{64}', raw[field]), 'Invalid digest')
    peak = raw['sampled_process_mib']
    require(type(peak) is int and peak * 2**20 >= .75 * probe.SIZE, 'Insufficient measured allocation')
    jobs = list(probe.controls()) if stage == 'smoke' else probe.grid()
    rows = review.sequence(raw['records'], len(jobs))
    for row, (key, _, _) in zip(rows, jobs):
        name, outcome, tokens, generated, elapsed = review.sequence(row, 5)
        require(name == key and outcome in CODE and type(tokens) is type(generated) is int
                and 0 < tokens <= probe.CTX - probe.LIMIT and 0 <= generated <= probe.LIMIT
                and type(elapsed) in (float, int) and 0 <= elapsed < math.inf, 'Invalid measurement')
    return rows


def compact(smoke, grid):
    protocol()
    controls = receipt(smoke, 'smoke')
    readings = receipt(grid, 'grid')
    require(smoke['template'] == grid['template'] and all(x[1] in metrics.BINARY for x in controls),
            'Different templates or failed smoke gate')
    hist, by_source, lengths = blank(), defaultdict(dict), defaultdict(dict)
    costs = {v: Counter(calls=0, input_tokens=0, output_tokens=0, elapsed_us=0, equal_order_pairs=0)
             for v in VIEWS}
    for name, outcome, prompt, generated, elapsed in readings:
        index, lang, key = name.split('.', 2)
        by_source[index, lang][key] = CODE[outcome]
        (view, ban, final, mention), pos = coordinates(key)
        lengths[index, lang, view, ban, final, mention, pos // 2][pos % 2] = prompt
        costs[view].update(calls=1, input_tokens=prompt, output_tokens=generated,
                           elapsed_us=round(elapsed * 1000))
    for (index, lang), decisions in by_source.items():
        add(hist, lang + '.' + probe.original.CASES[int(index)].axis, decisions)
    for (_, _, view, *_), size in lengths.items():
        costs[view]['equal_order_pairs'] += int(size[0] == size[1])
    return dict(registration=REG, template=grid['template'], rendered=grid['rendered'], codes=CODE,
                smoke=[v[1] for v in controls], sampled_process_mib=grid['sampled_process_mib'],
                costs={v: dict(c) for v, c in costs.items()}, patterns=histogram(hist))


def tabulate(hist):
    review.keys(hist, GROUPS)
    result = {v: defaultdict(Counter) for v in VIEWS}
    for group, views in hist.items():
        review.keys(views, VIEWS)
        for view, patterns in views.items():
            require(type(patterns) is dict and patterns, 'Empty histogram')
            orientation = Counter()
            for token, n in patterns.items():
                require(re.fullmatch('[EL][0-8]{4}', token) and type(n) is int and 1 <= n <= 5,
                        'Invalid frequency or four-cell pattern')
                orientation[token[0]] += n
                gold = ('local', 'local', 'external', 'external')
                if token[0] == 'E':
                    gold = gold[::-1]
                values = tuple(DECODE[x] for x in token[1:])
                counts, bounds = metrics.square('switch', gold, values)
                for label, expected in [('first', (gold[0], gold[2], gold[0], gold[2])),
                                        ('last', (gold[2], gold[0], gold[2], gold[0]))]:
                    counts[label + '_match'] = int(values == expected)
                block = result[view][group]
                for k, v in counts.items():
                    block[k] += n * v
                for k, v in zip(('edge_low', 'edge_high', 'sharp_low', 'sharp_high'), bounds):
                    block[k] += n * v
            require(orientation == {'E': 5, 'L': 5}, 'Unbalanced orientation')
            result[view]['all'].update(result[view][group])
    for view, groups in result.items():
        for block in groups.values():
            for k in ('edge_low', 'edge_high', 'sharp_low', 'sharp_high'):
                block[k] /= block['squares']
            if not block['invalid']:
                require(block['order_flip'] - block['scope_flip'] ==
                        2 * (block['pattern:order_only'] - block['pattern:scope_only']), 'Count mismatch')
    return result


def replay(data):
    review.keys(data, ('registration', 'template', 'rendered', 'codes', 'smoke', 'sampled_process_mib',
                       'costs', 'patterns'))
    require(data['registration'] == REG and data['codes'] == CODE, 'Unexpected study or code table')
    for k in ('template', 'rendered'):
        require(type(data[k]) is str and re.fullmatch('[a-f0-9]{64}', data[k]), 'Invalid digest')
    require(type(data['sampled_process_mib']) is int and data['sampled_process_mib'] * 2**20 >= .75 * probe.SIZE,
            'Insufficient measured allocation')
    require(all(x in metrics.BINARY for x in review.sequence(data['smoke'], 4)), 'Invalid smoke outcome')
    review.keys(data['costs'], VIEWS)
    for cost in data['costs'].values():
        review.keys(cost, ('calls', 'input_tokens', 'output_tokens', 'elapsed_us', 'equal_order_pairs'))
        require(all(type(n) is int and n >= 0 for n in cost.values()) and cost['calls'] == 160
                and 160 <= cost['input_tokens'] <= 160 * (probe.CTX - probe.LIMIT)
                and cost['output_tokens'] <= 160 * probe.LIMIT and cost['equal_order_pairs'] <= 80,
                'Invalid resource totals')
    return dict(qwen=tabulate(reference()), granite=tabulate(data['patterns']), costs=data['costs'],
                smoke=data['smoke'], sampled_process_mib=data['sampled_process_mib'])


def sensitivity():
    """Post hoc partition check. No extra Granite conditions or independent data."""
    fields = ('calls', 'squares', 'order_pairs', 'scope_pairs', 'order_flip', 'scope_flip',
              'correct', 'joint_correct', 'first_match', 'last_match', 'invalid', 'edge_low', 'edge_high')
    panels = {}
    for panel in ('00', '01', '10', '11'):
        results = tabulate(reference(panel))
        panels[panel] = {v: {k: results[v]['all'][k] for k in fields} for v in VIEWS}
    return panels


def raw_stage(folder, name):
    directory = folder / name
    require(directory.is_dir() and not (directory / 'stopped.json').exists(), 'Stopped or absent stage')
    return json.loads((directory / 'complete.json').read_bytes(), object_pairs_hook=review.unique)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--reference', action='store_true')
    mode.add_argument('--panels', action='store_true', help='Historical Qwen partition check only')
    mode.add_argument('--raw', type=Path)
    mode.add_argument('--replay', type=Path)
    cli.add_argument('--export', type=Path)
    args = cli.parse_args()
    if args.export and not args.raw:
        cli.error('Only verified raw stages can be exported')
    if args.panels:
        result = dict(qwen_panels=sensitivity())
    elif args.reference:
        result = dict(qwen=tabulate(reference()))
    else:
        data = (compact(*(raw_stage(args.raw, k) for k in ('smoke', 'grid')))
                if args.raw else review.read(args.replay))
        result = replay(data)
        if args.export:
            with args.export.open('xb') as f:
                f.write(review.canonical(data) + b'\n')
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
