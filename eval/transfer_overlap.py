"""Cross-check matched configuration differences without releasing source IDs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_transfer as study, transfer_pairs, scope_review as review

require = review.require
MODELS = ('qwen', 'granite')
ARCHIVE = 'b74321877fbdfcd5e662683045d61a3e16d967840cd3d206026bad754835b892'


def extract(original, transfer):
    previous = transfer_pairs.reference(original)
    stages = [study.raw_stage(transfer, k) for k in ('smoke', 'grid')]
    packet = study.compact(*stages)
    require(sha256(review.canonical(packet) + b'\n').hexdigest() == ARCHIVE,
            'Not the reviewed paced run')
    current = {key: value for key, value, *_ in stages[1]['records']}
    return aggregate(previous, current)


def aggregate(previous, current):
    joined = transfer_pairs.join(previous, current)
    cases = defaultdict(dict)
    error = {v: {kind: Counter() for kind in ('prohibited', 'allowed')} for v in study.VIEWS}
    for key in previous:
        i, lang, ban, assignment, scope, mention, order, view = key.split('.')
        local = (scope == 'F') == (ban == assignment)
        values = previous[key], current[key]
        require(all(x in ('local', 'external') for x in values), 'Binary transfer archive required')
        pattern = ''.join(str(int((x == 'local') != local)) for x in values)
        error[view]['prohibited' if local else 'allowed'][pattern] += 1
        cases[i, lang, ban, assignment, mention, view][scope, order] = values
    effects = defaultdict(Counter)
    for (i, _, _, _, _, view), cells in cases.items():
        require(len(cells) == 4, 'Incomplete square')
        for model, (a, b, c, d) in zip(MODELS, zip(*(cells[g,o] for g in 'DF' for o in ('DF','FD')))):
            effects[i][model, view] += int(a != b) + int(c != d) - int(a != c) - int(b != d)
    deltas = {}
    for model in MODELS:
        diff = Counter(x[model, 'record'] - x[model, 'prose'] for x in effects.values())
        deltas[model] = [[k, n] for k, n in sorted(diff.items())]
    return dict(original=study.QWEN, transfer=ARCHIVE, errors=error, format_changes=deltas,
                # Avoid publishing any per-source keys or call records.
                joint={v: [joined[v]['counts'][k] for k in
                           ('both_correct','qwen_only','granite_only','neither_correct')] for v in study.VIEWS})


def replay(packet):
    review.keys(packet, ('original','transfer','errors','format_changes','joint'))
    require(packet['original'] == study.QWEN and packet['transfer'] == ARCHIVE, 'Unrecognized archive')
    path = study.probe.ROOT / 'docs/results/transfer_counts.json'
    require(sha256(path.read_bytes()).hexdigest() == ARCHIVE, 'Changed transfer margins')
    data = study.replay(review.read(path))
    for name, fields in [('errors', study.VIEWS), ('joint', study.VIEWS), ('format_changes', MODELS)]:
        review.keys(packet[name], fields)
    results = {}
    for view in study.VIEWS:
        errors = packet['errors'][view]
        review.keys(errors, ('prohibited','allowed'))
        for kind, field in [('prohibited','false_external'), ('allowed','false_local')]:
            counts = errors[kind]
            require(isinstance(counts, dict) and set(counts) <= {'00','01','10','11'} and
                    all(type(n) is int and n > 0 for n in counts.values()) and sum(counts.values()) == 80,
                    'Malformed joint errors')
            for i, model in enumerate(MODELS):
                require(sum(n for k,n in counts.items() if k[i] == '1') == data[model][view]['all'][field],
                        'Wrong error margins')
        joint = review.sequence(packet['joint'][view], 4)
        require(all(type(n) is int and n >= 0 for n in joint) and sum(joint) == 40 and
                all(joint[0] + joint[i+1] == data[m][view]['all']['joint_correct']
                    for i,m in enumerate(MODELS)), 'Wrong joint margins')
    for model, histogram in packet['format_changes'].items():
        rows = review.sequence(histogram)
        counts = {}
        for row in rows:
            k, n = review.sequence(row, 2)
            require(type(k) is type(n) is int and -16 <= k <= 16 and not k % 2
                    and k not in counts and 0 < n <= 10, 'Invalid source change')
            counts[k] = n
        total = sum(k*n for k,n in counts.items())
        def gap(view):
            cells = data[model][view]['all']
            return cells['order_flip'] - cells['scope_flip']
        require(sum(counts.values()) == 10 and total == gap('record') - gap('prose'),
                'Source distribution does not match the reported gaps')
        results[model] = dict(record_minus_prose=total / 80,
                              omit_one=[(total-max(counts))/72, (total-min(counts))/72],
                              positive=sum(n for k,n in counts.items() if k>0),
                              zero=counts.get(0,0), negative=sum(n for k,n in counts.items() if k<0))
    return dict(format_change=results, errors=packet['errors'], joint=packet['joint'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay', type=Path)
    cli.add_argument('--original', type=Path)
    cli.add_argument('--transfer', type=Path)
    cli.add_argument('--export', type=Path)
    args = cli.parse_args()
    if args.replay and not (args.export or args.original or args.transfer):
        bundle = review.read(args.replay)
    elif not args.replay and args.original and args.transfer:
        bundle = extract(args.original, args.transfer)
    else:
        cli.error('Provide a replay archive OR the two complete private directories')
    result = replay(bundle)
    if args.export:
        with args.export.open('xb') as stream:
            stream.write(review.canonical(bundle) + b'\n')
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
