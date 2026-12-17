"""Private original-input joins and public aggregate checks for the alias controls."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import analyze_alias as alias, analyze_transfer as transfer, transfer_pairs
from eval.scope_review import require, keys

GRID = 'd9b2ab856a6bd6b1991bbc29e41d35d6e87674e8d02b8f66b91da876c1dba660'
SMOKE = '7dbb05c80cbfe4a336b6a5915fcbd9574775f0ab9eabb9ae2257ed6f45b9765d'


def historical(model, directory):
    """Reject a substitute run or invented correspondence between histograms."""
    if model == 'qwen':
        return transfer_pairs.reference(directory)
    require(model == 'granite', 'Unknown historical model')
    stages = []
    for stage, digest in [('smoke', SMOKE), ('grid', GRID)]:
        path = directory / stage / 'complete.json'
        require(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == digest,
                'Unexpected historical receipt')
        stages.append(transfer.raw_stage(directory, stage))
    transfer.replay(transfer.compact(*stages))
    return {row[0]: row[1] for row in stages[1]['records']}


def signatures(before, after):
    """Aggregate all 20 matched squares, retaining language but no source index."""
    anchors = alias.anchors()
    require(set(before) == {k for k, _, _ in alias.design.base.grid()} and
            set(after) == {k for k, _, _ in alias.design.jobs()}, 'Incomplete join inputs')
    result = {}
    for lang in alias.LANGS:
        counts = Counter()
        for i in range(10):
            names = [f'{i}.{lang}.{g}.{o}.original.negative' for g, o in alias.CELLS]
            old = [before[anchors[name]] for name in names]
            new = [after[name] for name in names]
            require(all(k in ('local', 'external') for k in old) and all(k in alias.CODE for k in new),
                    'Unknown or missing observation')
            counts[alias.orientation(i, lang) + ''.join(alias.CODE[x] for x in old + new)] += 1
        result[lang] = dict(counts)
    return result


def compare(raw, model, directory):
    alias.verify_plan()
    alias.validate(raw, model)
    return signatures(historical(model, directory), {row[0]: row[1] for row in raw['records']})


def replay(hist, model_summary):
    keys(hist, alias.LANGS)
    total = Counter(calls=0, same=0, to_local=0, to_external=0, unresolved=0,
                    changed_squares=0, incomplete_squares=0, joint_gains=0, joint_losses=0)
    previous = Counter()
    data = model_summary['patterns']['original.negative']
    for lang, patterns in hist.items():
        require(type(patterns) is dict and patterns, 'Empty comparison')
        check = Counter()
        for pattern, n in patterns.items():
            require(type(pattern) is str and len(pattern) == 9 and pattern[0] in 'EL'
                    and set(pattern[1:5]) <= {'0', '1'} and set(pattern[5:]) <= set(alias.DECODE)
                    and type(n) is int and 1 <= n <= 10, 'Invalid joint frequency')
            old = pattern[:5]
            new = pattern[0] + pattern[5:]
            check[new] += n
            before, after = (tuple(alias.DECODE[x] for x in s[1:]) for s in (old, new))
            changes = alias.transitions(before, after)
            for key, m in changes.items():
                total[key] += m*n
            total['calls'] += 4*n
            total['changed_squares'] += n*int(changes['to_local'] + changes['to_external'] > 0)
            total['incomplete_squares'] += n*int(changes['unresolved'] > 0)
            baseline, _ = alias.score(old)
            repeated, _ = alias.score(new)
            for key in ('order_flip', 'scope_flip', 'joint_correct', 'false_external', 'false_local'):
                previous[key] += n*baseline[key]
            total['joint_gains'] += n*int(repeated['joint_correct'] > baseline['joint_correct'])
            total['joint_losses'] += n*int(repeated['joint_correct'] < baseline['joint_correct'])
        require(dict(check) == data[lang], 'Repeated margins differ from the frozen alias run')
    require(total['calls'] == 80, 'Incomplete matched set')
    return dict(agreement=dict(total), historical=dict(previous))


def anchor_sensitivity(model, matched):
    """Replace the repeated original baseline, not the two mapping arms.

    This is an observed rerun comparison. It cannot bound changes to inputs
    for which only one realization exists. No significance inference.
    """
    old = matched['historical']
    agreement = matched['agreement']
    tables = model['tables']
    repeated = tables['original.negative']
    require(agreement['calls'] == 80, 'Expected exactly 20 four-cell controls')
    old_gap = (old['order_flip'] - old['scope_flip']) / 40
    # Each changed vertex changes at most one order and one scope edge.
    # Per square the range is [-1,1]; there are 20 equally weighted squares.
    changed = agreement['to_local'] + agreement['to_external']
    budget = min(2, (changed + agreement['unresolved']) / 20)
    lower, upper = repeated['bounds']
    require(max(abs(lower - old_gap), abs(upper - old_gap)) <= budget + 1e-12,
            'Repeated contrast exceeds the change budget')
    mapped = [sum(tables[color + '.negative']['bounds'][side] for color in ('blue','green')) / 2
              for side in (0,1)]
    old_contrast = [x - old_gap for x in mapped]
    new_contrast = model['primary']['bounds']
    envelope = [min(new_contrast[0], old_contrast[0]), max(new_contrast[1], old_contrast[1])]
    both_sign = ('positive' if envelope[0] > 1e-12 else 'negative' if envelope[1] < -1e-12
                 else 'zero' if max(map(abs, envelope)) < 1e-12 else 'not_strictly_preserved')
    return dict(old_gap=old_gap, repeated_gap_bounds=list(repeated['bounds']), changed=changed,
                unresolved=agreement['unresolved'], maximum_anchor_shift=budget,
                using_old_bounds=old_contrast, using_current_bounds=new_contrast,
                direction_with_either_reference=both_sign)


def replay_all(bundle, controls):
    # Reject a comparison from a different run, even with identical totals.
    studies = alias.replay(bundle)
    keys(controls, ('registration', 'archive', 'models'))
    require(controls['registration'] == alias.REG and controls['archive'] == alias.review.digest(bundle),
            'Unexpected comparison archive')
    keys(controls['models'], bundle['models'])
    results = {name: replay(controls['models'][name], block) for name, block in bundle['models'].items()}
    for name, matched in results.items():
        matched['anchor_sensitivity'] = anchor_sensitivity(studies[name], matched)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--export', type=Path)
    for model in alias.design.MODELS:
        parser.add_argument('--' + model, nargs=2, metavar=('CURRENT_STAGE', 'PRIOR_BUNDLES'), type=Path)
    args = parser.parse_args()
    bundle = alias.review.read(args.archive)
    alias.replay(bundle)
    dirs = {k: getattr(args, k) for k in alias.design.MODELS if getattr(args, k)}
    if args.replay:
        if args.export or dirs:
            parser.error('Do not mix replay with private inputs')
        data = alias.review.read(args.replay)
    else:
        if set(dirs) != set(bundle['models']):
            parser.error('Expected every completed configuration in the archive')
        stages = {k: alias.read_stage(paths[0]) for k, paths in dirs.items()}
        require(alias.compact(stages) == bundle, 'Current receipts differ from the archive')
        data = dict(registration=alias.REG, archive=alias.review.digest(bundle),
                    models={k: compare(stages[k], k, paths[1]) for k, paths in dirs.items()})
    report = replay_all(bundle, data)
    if args.export:
        with args.export.open('xb') as stream:
            stream.write(alias.review.canonical(data) + b'\n')
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
