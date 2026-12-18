"""Re-pair existing checker decisions; these checks do not implement a router."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_alignment as panel

# Policy-major indices: XOR 1 swaps order; XOR 2 swaps policy, reversing
# the required action by design. A test checks the starting decision too.
CHECKS = {'none': (0,), 'order': (0, 1), 'scope': (0, 2),
          'both': (0, 1, 2), 'square': (0, 1, 2, 3)}
CLASSES = ('prohibited', 'allowed')
OUTCOMES = ('correct', 'wrong', 'review')


def keeps(code, start, check):
    """Apply a consistency test without seeing any labels or reference action."""
    answer = code[start]
    if answer not in ('0', '1'):
        return False
    opposite = '1' if answer == '0' else '0'
    return all(code[start ^ edit] == (opposite if edit >= 2 else answer)
               for edit in CHECKS[check])


def profile(squares):
    """Count all four possible starts, not independent observations."""
    totals = Counter()
    sizes = Counter()
    n = 0
    for first, code in squares:
        if (first not in ('L', 'E') or not isinstance(code, str) or len(code) != 4
                or not set(code) <= panel.DECODE.keys()):
            raise ValueError('Invalid target or decision code')
        n += 1
        target = '0011' if first == 'L' else '1100'
        right = sum(x == y for x, y in zip(code, target))
        wrong = sum(x in '01' and x != y for x, y in zip(code, target))
        sizes['correct', right] += 1
        sizes['wrong', wrong] += 1
        for i, (answer, gold) in enumerate(zip(code, target)):
            group = CLASSES[int(gold)]
            for check in CHECKS:
                status = 'review'
                if keeps(code, i, check):
                    status = 'correct' if answer == gold else 'wrong'
                totals[check, group, status] += 1
    if not n:
        raise ValueError('Empty panel')
    # A fully conforming square can be perfect OR inverted. With only the
    # adjacent checks, a triple of right (wrong) answers adds one start.
    for state in ('correct', 'wrong'):
        for name, extra in [('square', 0), ('both', sizes[state, 3])]:
            observed = sum(totals[name, group, state] for group in CLASSES)
            if observed != 4 * sizes[state, 4] + extra:
                raise ValueError('Inconsistent three- or four-corner total')
    return {name: {c: {s: totals[name, c, s] for s in OUTCOMES} for c in CLASSES}
            for name in CHECKS}


def blocks(patterns, arm):
    for token, count in patterns.items():
        for lang in panel.LANGS:
            offset = 1 + 8 * panel.LANGS.index(lang) + 4 * panel.ARMS.index(arm)
            for _ in range(count):
                yield token[0], token[offset:offset + 4]


def replay(packet):
    scoring = panel.replay(packet)
    out = dict.fromkeys(panel.MODELS)
    for model, data in packet['models'].items():
        out[model] = {}
        for arm in panel.ARMS:
            rows = profile(blocks(data['patterns'], arm))
            reference = scoring[model]['arms'][arm]
            for c, error in zip(CLASSES, ('false_external', 'false_local')):
                if (rows['none'][c]['wrong'] != reference[error]
                        or rows['square'][c]['correct'] != 2 * reference['joint_correct']
                        or rows['scope'][c]['correct'] != reference['scope_both_correct']
                        or any(sum(r[c].values()) != reference[c] for r in rows.values())):
                    raise ValueError('Inconsistent class totals')
            out[model][arm] = rows
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', required=True, type=Path)
    print(json.dumps(replay(panel.review.read(parser.parse_args().replay)), sort_keys=True))
