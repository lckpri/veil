"""Retrospective consistency under three names, stratified by the reference decision."""
from collections import Counter
from itertools import product

import argparse
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_alias as alias
from eval.scope_review import require, keys


def summarize(raw, model):
    alias.validate(raw, model)
    obs = {k: v for k, v, *_ in raw['records']}
    counts = {word: {'local': Counter(), 'external': Counter()} for word in alias.design.WORDING}
    for i, lang, scope, order in product(range(10), alias.LANGS, 'DF', ('DF','FD')):
        draft_local = alias.orientation(i, lang) == 'L'
        target = 'local' if draft_local == (scope == 'D') else 'external'
        for word in alias.design.WORDING:
            vals = [obs[f'{i}.{lang}.{scope}.{order}.{name}.{word}'] for name in alias.design.LABELS]
            signature = ''.join('1' if x == target else '0' if x in ('local','external') else '?' for x in vals)
            counts[word][target][signature] += 1
    return {word: {label: dict(hist) for label, hist in groups.items()} for word, groups in counts.items()}


def validate(hist, block):
    """Check per-class margins and all three pairwise transition tables."""
    keys(hist, alias.design.WORDING)
    result = {}
    for word, groups in hist.items():
        keys(groups, ('local','external'))
        names = [name + '.' + word for name in alias.design.LABELS]
        tallies = {name: Counter() for name in names}
        changes = {f'{names[i]}:{names[j]}':Counter() for i,j in ((0,1),(0,2),(1,2))}
        result[word] = {}
        for label, counts in groups.items():
            require(type(counts) is dict and counts, 'Missing class histogram')
            category = Counter()
            wrong = 'external' if label == 'local' else 'local'
            for sig, n in counts.items():
                require(type(sig) is str and len(sig)==3 and set(sig) <= {'0','1','?'} and
                        type(n) is int and 1 <= n <= 40, 'Invalid name signature')
                group = ('unresolved' if '?' in sig else 'stable_right' if sig == '111' else
                         'stable_wrong' if sig == '000' else 'split_aliases' if sig[1] != sig[2] else
                         'both_help' if sig[1] == '1' else 'both_hurt')
                category[group] += n
                for name, bit in zip(names, sig):
                    tallies[name][label,bit] += n
                for i,j in ((0,1),(0,2),(1,2)):
                    left, right = sig[i], sig[j]
                    event = ('unresolved' if '?' in (left,right) else 'same' if left == right else
                             'to_' + (label if right == '1' else wrong))
                    changes[names[i]+':'+names[j]][event] += n
            require(sum(category.values()) == 40, 'Wrong label denominator')
            result[word][label] = dict(category)
        for name, c in tallies.items():
            target = block['tables'][name]['counts']
            require(c['local','0'] == target['false_external'] and c['external','0'] == target['false_local']
                    and c['local','?'] == target.get('undecided_on:local',0)
                    and c['external','?'] == target.get('undecided_on:external',0), 'Disagreement with label totals')
        for pair, actual in changes.items():
            require(dict(actual) == block['changes'][pair], 'Disagreement with transition totals')
    return result


def replay(bundle, receipt):
    studies = alias.replay(bundle)
    keys(receipt, ('registration', 'archive', 'models'))
    require(receipt['registration'] == alias.REG and receipt['archive'] == alias.review.digest(bundle),
            'Agreement data from a different study')
    keys(receipt['models'], bundle['models'])
    return {name: validate(groups, studies[name]) for name, groups in receipt['models'].items()}


def compact(stages, bundle):
    require(alias.compact(stages) == bundle, 'Stage/archive mismatch')
    return dict(registration=alias.REG, archive=alias.review.digest(bundle),
                models={name: summarize(stage, name) for name, stage in stages.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--export', type=Path)
    for key in alias.design.MODELS:
        parser.add_argument('--' + key, type=Path)
    args = parser.parse_args()
    dirs = {k: getattr(args,k) for k in alias.design.MODELS if getattr(args,k)}
    bundle = alias.review.read(args.archive)
    alias.replay(bundle)
    if args.replay and not dirs and not args.export:
        data = alias.review.read(args.replay)
    elif not args.replay and set(dirs) == set(bundle['models']):
        data = compact({k: alias.read_stage(folder) for k,folder in dirs.items()}, bundle)
    else:
        parser.error('Replay a summary or give all complete stages')
    results = replay(bundle, data)
    if args.export:
        with args.export.open('xb') as out:
            out.write(alias.review.canonical(data) + b'\n')
    print(json.dumps(results, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
