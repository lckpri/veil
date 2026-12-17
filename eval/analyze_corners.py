"""Post hoc omission check: does a passing three-cell subset extend to its fourth?"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_transfer as transfer, scope_review as review

CORNERS = ('D/DF', 'D/FD', 'F/DF', 'F/FD')


def count(hist):
    """Each token encodes the draft target followed by four actual decision codes."""
    correct = Counter()
    passes = Counter()
    binary = {transfer.CODE[k] for k in ('local', 'external')}
    for token, n in hist.items():
        review.require(len(token) == 5 and token[0] in 'LE' and set(token[1:]) <= binary
                       and type(n) is int and n > 0, 'Expected complete binary squares')
        draft = token[0] == 'L'
        hit = [(code == transfer.CODE['local']) == (draft if i < 2 else not draft)
               for i, code in enumerate(token[1:])]
        correct[sum(hit)] += n
        for i, name in enumerate(CORNERS):
            passes[name] += n * all(hit[:i] + hit[i+1:])
    review.require(sum(correct.values()) > 0 and sum(passes.values()) == 4*correct[4] + correct[3],
                   'Empty or inconsistent omission counts')
    return dict(squares=sum(correct.values()), correct_cells=[correct[i] for i in range(5)],
                three_pass=dict(passes), four_pass=correct[4],
                hidden_failures={name: passes[name] - correct[4] for name in CORNERS})


def original():
    data = transfer.protocol()
    full = {view: Counter() for view in transfer.VIEWS}
    for group in data['patterns'].values():
        for bits, n in group.items():
            cells = dict(zip(data['order'], bits))
            for b, f, mention, view in product('01', '01', ('DF', 'FD'), transfer.VIEWS):
                token = ('L' if b != f else 'E') + ''.join(
                    cells['.'.join((b, f, g, mention, order, view))]
                    for g, order in product('DF', ('DF', 'FD')))
                full[view][token] += n
    return {view: count(hist) for view, hist in full.items()}


def analyze():
    packet = review.read(transfer.probe.ROOT / 'docs/results/transfer_counts.json')
    margins = transfer.replay(packet)
    result = {'full_qwen': original()}
    for model, grouped in [('qwen', transfer.reference()), ('granite', packet['patterns'])]:
        result[model] = {}
        for view in transfer.VIEWS:
            hist = Counter()
            for group in grouped.values():
                hist.update(group[view])
            block = count(hist)
            ref = margins[model][view]['all']
            review.require(block['squares'] == ref['squares'] and block['four_pass'] == ref['joint_correct']
                           and sum(k*n for k,n in enumerate(block['correct_cells'])) == ref['correct'],
                           'Disagreement with the complete panel')
            result[model][view] = block
    return result


if __name__ == '__main__':
    print(json.dumps(analyze(), sort_keys=True))
