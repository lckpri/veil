"""What is lost when an audit releases pair tables but discards square linkage?"""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import argparse
import json
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_alignment as panel
from eval import analyze_transfer as transfer

CODES = tuple(''.join(bits) for bits in product('01', repeat=4))


def edge_bounds(n, ones, pairs):
    """Integer bounds for all-right counts given binary vertex and edge margins.

    Vertices 0,1,2,3 are policy-major. Pairs counts (01, 13, 02, 23)
    specify how often both vertices passed at the ends of each edge.
    """
    if type(n) is not int or n < 0 or len(ones) != 4 or len(pairs) != 4 or any(
            type(v) is not int or not 0 <= v <= n for v in (*ones, *pairs)):
        raise ValueError('Expected nonnegative counts bounded by the panel size')

    def path(mid, left, right):
        # For each value of the middle vertex, intersect two subsets:
        # those with correct endpoints 0 and 3 respectively.
        intervals = []
        for total, a, b in [(mid, left, right), (n-mid, ones[0]-left, ones[3]-right)]:
            if not (0 <= a <= total and 0 <= b <= total):
                raise ValueError('Infeasible edge table')
            intervals.append((max(0, a+b-total), min(a, b)))
        return intervals

    paths = [path(ones[1], *pairs[:2]), path(ones[2], *pairs[2:])]
    low, high = n+1, -1
    # x is the unobserved number correct at both ends of diagonal 03.
    first = max(sum(lo for lo, _ in t) for t in paths)
    last = min(sum(hi for _, hi in t) for t in paths)
    for x in range(first, last+1):
        bounds = [(max(a, x-d), min(b, x-c)) for ((a, b), (c, d)) in paths]
        (lb, ub), (lc, uc) = bounds
        # Pair the two paths freely inside each diagonal stratum. Only
        # the 11 stratum can contribute an all-correct square.
        low = min(low, max(0, lb+lc-x))
        high = max(high, min(ub, uc))
    if high < low:
        raise ValueError('The two paths require incompatible diagonal counts')
    return low, high


def identify(hist):
    """Input bits represent correctness, not the classifier's binary responses."""
    if not isinstance(hist, dict) or not hist or any(k not in CODES or type(v) is not int or v <= 0 for k, v in hist.items()):
        raise ValueError('Expected nonempty four-bit correctness histogram')
    n = sum(hist.values())
    ones = [sum(v for k, v in hist.items() if k[i] == '1') for i in range(4)]
    pairs = [sum(v for k, v in hist.items() if k[i] == k[j] == '1')
             for i, j in ((0, 1), (1, 3), (0, 2), (2, 3))]
    lo, hi = edge_bounds(n, ones, pairs)
    actual = hist.get('1111', 0)
    # With all four leave-one-out tables fixed, changing one cell count
    # forces equal and opposite changes at each of its four neighbors.
    even, odd = [min(hist.get(k, 0) for k in CODES if k.count('1') % 2 == bit)
                 for bit in range(2)]
    triples = [actual-even, actual+odd]
    if not (0 <= lo <= triples[0] <= actual <= triples[1] <= hi <= n):
        raise ValueError('Inconsistent nested margins')
    return {'squares': n, 'actual': actual, 'edges': [lo, hi], 'triples': triples}


def joint_bounds(squares):
    """Convert verdicts to correctness. A malformed reply never counts as correct."""
    hist = Counter()
    for first, code in squares:
        if (first not in ('L', 'E') or not isinstance(code, str) or len(code) != 4
                or not set(code) <= panel.DECODE.keys()):
            raise ValueError('Invalid target or decision code')
        target = '0011' if first == 'L' else '1100'
        hist[''.join('1' if x == y else '0' for x, y in zip(code, target))] += 1
    return identify(hist)


def summarize(groups):
    """Pool or condition on the supplied strata, without pairing rows across them."""
    if not groups or not all(groups.values()):
        raise ValueError('Expected nonempty strata')
    pooled = joint_bounds(x for group in groups.values() for x in group)
    parts = [joint_bounds(group) for group in groups.values()]
    for key in ('edges', 'triples'):
        lo, hi = map(sum, zip(*(r[key] for r in parts)))
        if not pooled[key][0] <= lo <= pooled['actual'] <= hi <= pooled[key][1]:
            raise ValueError('Inconsistent stratified bounds')
        pooled['stratified_' + key] = [lo, hi]
    return pooled


def aligned(packet):
    scoring = panel.replay(packet)
    result = dict.fromkeys(panel.MODELS)
    for model, data in packet['models'].items():
        result[model] = {}
        for arm in panel.ARMS:
            groups = defaultdict(list)
            for sig, n in data['patterns'].items():
                for lang, start in zip(panel.LANGS, (1, 9)):
                    i = start + 4 * panel.ARMS.index(arm)
                    groups[lang, sig[0]].extend([(sig[0], sig[i:i+4])] * n)
            row = summarize(groups)
            if (row['squares'] != 40 or len(groups) != 4
                    or row['actual'] != scoring[model]['arms'][arm]['joint_correct']):
                raise ValueError('Unexpected development panel')
            result[model][arm] = row
    return result


def matched(packet):
    transfer.replay(packet)
    if packet['codes'] != panel.CODES:
        raise ValueError('Incompatible decision encoding')
    result = {}
    for model, archive in [('qwen', transfer.reference()), ('granite', packet['patterns'])]:
        result[model] = {}
        for view in ('prose', 'record'):
            groups = defaultdict(list)
            for group, views in archive.items():
                for token, n in views[view].items():
                    groups[group, token[0]].extend([(token[0], token[1:])] * n)
            row = summarize(groups)
            if row['squares'] != 40 or len(groups) != 8:
                raise ValueError('Unexpected matched panel')
            result[model][view] = row
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument('--alignment', type=Path)
    args.add_argument('--transfer', type=Path)
    choice = parser.parse_args()
    packet = panel.review.read(choice.alignment or choice.transfer)
    print(json.dumps((aligned if choice.alignment else matched)(packet), sort_keys=True))
