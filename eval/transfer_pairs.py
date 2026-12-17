"""Optional private source join for the 320-condition transfer probe.

The public scope archive alone cannot identify which languages, cases and
models to pair. Require the five original signed-off bundles and validate all
1,280 observations first. Emit counts only; never output a paired case table.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_invariance, analyze_transfer as archive, probe_transfer as probe
from eval import scope_metrics as metrics, scope_review as review

BUNDLES = {
    'A': '7e0b86df8726590cf678a5befad4038afe1c8b4166aceb6cc36d4200cd27e436',
    'B': '8c9a6e800de028cd4194d8aad9537716cda2697e41b111ca79f10c8f752e8290',
    'C': 'd0a616d623ce38913ea0d5e747a6c47b25093b26b8960709ef835b7966d87151',
    'D': '44110728c604208b260a9c015d030467871883acea112ba3df6429491ce688e8',
    'E': '8014a7e6d33ec67594faf0a0a1d2c366c259e2877fbdfe8fd3028a65710cb6c2',
}
require = review.require


def reference(directory):
    archive.protocol()
    observed = {}
    for tag, expected in BUNDLES.items():
        path = directory / (tag + '.json')
        require(path.is_file() and not path.is_symlink(), 'Expected original collection bundle')
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == expected, 'Unexpected original collection digest')
        block = json.loads(raw, object_pairs_hook=review.unique)
        review.keys(block, ('complete', 'data'))
        data = analyze_invariance.validate_block(tag, block['complete'], block['data'],
                    design=probe.original, registration=probe.SOURCE)
        require(not observed.keys() & data.keys(), 'Duplicate historical source')
        observed.update(data)
    require(set(observed) == set(range(10)), 'Incomplete original sources')
    result = {}
    for name, _, _ in probe.grid():
        index, key = name.split('.', 1)
        result[name] = observed[int(index)][key][0].value
    return result


def direction(lo, hi):
    if lo > 0:
        return 'positive'
    if hi < 0:
        return 'negative'
    if lo == hi == 0:
        return 'zero'
    return 'unresolved'


def join(old, new=None):
    """Both languages and both bans stay within a source. No inferential tests."""
    expected = {key for key, _, _ in probe.grid()}
    models = {'qwen': old}
    if new is not None:
        models['granite'] = new
    sources = defaultdict(dict)
    for model, rows in models.items():
        require(set(rows) == expected and all(x in archive.CODE for x in rows.values()),
                'Missing or unrecognized transfer observation')
        for name, value in rows.items():
            index, lang, key = name.split('.', 2)
            (view, ban, assignment, mention), pos = archive.coordinates(key)
            square = sources[view, index, lang, ban, assignment, mention].setdefault(model, {})
            require(pos not in square, 'Duplicate cell')
            square[pos] = value
    require(len(sources) == 80, 'Expected 80 matched squares')
    effects = defaultdict(list)
    counts = {view: Counter() for view in archive.VIEWS}
    for (view, index, _, ban, final, _), cells in sources.items():
        gold = ('external', 'external', 'local', 'local')
        if ban != final:
            gold = gold[::-1]
        correct = {}
        for model in models:
            values = tuple(cells[model][i] for i in range(4))
            tally, bounds = metrics.square('switch', gold, values)
            effects[view, index, model].append(bounds[2:])
            correct[model] = tally['joint_correct']
            counts[view][model + '_invalid'] += tally['invalid']
        if new is not None:
            transition = ('both_correct' if all(correct.values()) else
                          'qwen_only' if correct['qwen'] else
                          'granite_only' if correct['granite'] else 'neither_correct')
            counts[view][transition] += 1
    result = {}
    for view in archive.VIEWS:
        histogram = {k: Counter() for k in models}
        if new is not None:
            histogram['granite_minus_qwen'] = Counter()
        for i in range(10):
            intervals = {}
            for model in models:
                squares = effects[view, str(i), model]
                require(len(squares) == 4, 'Expected both languages and ban polarities per source')
                lo, hi = (sum(column) / 4 for column in zip(*squares))
                histogram[model][direction(lo, hi)] += 1
                intervals[model] = (lo, hi)
            if new is not None:
                a, b = intervals['qwen']
                c, d = intervals['granite']
                histogram['granite_minus_qwen'][direction(c - b, d - a)] += 1
        result[view] = dict(sources=10, squares=40, directions=histogram, counts=counts[view])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True, type=Path)
    parser.add_argument('--transfer', type=Path)
    args = parser.parse_args()
    old = reference(args.original)
    new = None
    if args.transfer:
        smoke, grid = [archive.raw_stage(args.transfer, s) for s in ('smoke', 'grid')]
        report = archive.replay(archive.compact(smoke, grid))
        new = {r[0]: r[1] for r in grid['records']}
    result = join(old, new)
    if new is not None:
        for view in archive.VIEWS:
            counts = result[view]['counts']
            for name in ('qwen', 'granite'):
                marginal = report[name][view]['all']
                require(counts['both_correct'] + counts[name + '_only'] == marginal['joint_correct']
                        and counts[name + '_invalid'] == marginal['invalid'], 'Wrong paired margins')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
