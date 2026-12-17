"""Re-pair the old scope archive by literal role-name exchanges, not field moves."""
from __future__ import annotations

from collections import Counter
from itertools import product
import json
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_transfer as archive, probe_scope as design

NAMES = {'zh': ('草稿', '终稿'), 'en': ('draft', 'final version')}
# Relative to the first cell: unchanged, policy only, request only, both.
EDGES = {'policy': ((0, 1), (2, 3)), 'request': ((0, 2), (1, 3)), 'both': ((0, 3), (1, 2))}


def exchange(text, language):
    left, right = NAMES[language]
    if text.count(left) != 1 or text.count(right) != 1:
        raise ValueError('Expected one occurrence of each version name')
    return re.sub(re.escape(left) + '|' + re.escape(right),
                  lambda m: right if m[0] == left else left, text)


def orbit(key):
    ban, final, role, mentions, order, view = key.split('.')
    for request, policy in product((False, True), repeat=2):
        yield '.'.join((ban, str(int(final) ^ request),
                        'DF'.replace(role, '') if policy else role,
                        mentions[::-1] if policy else mentions,
                        order[::-1] if request else order, view))


def target(key):
    ban, final, role, *_ = key.split('.')
    return (role == 'F') == (ban == final)


def verify_rendering():
    count = 0
    for case in design.CASES:
        generated = design.calls(case)
        for name, (pol, req) in generated.items():
            lang, key = name.split('.', 1)
            swapped = exchange(pol, lang), exchange(req, lang)
            for j, other in enumerate(orbit(key)):
                expected = (swapped[0] if j & 1 else pol, swapped[1] if j & 2 else req)
                if (generated[lang + '.' + other] != expected
                        or (target(key) != target(other)) != (j in (1, 2))):
                    raise ValueError('Not a pure name exchange or inconsistent label')
                count += 1
    return count


def classify(values, reference):
    if len(values) != 4 or any(type(v) is not bool for v in (*values, reference)):
        raise ValueError('Complete binary square required')
    ok = [value == (reference if i in (0, 3) else not reference) for i, value in enumerate(values)]
    a, b, c, d = values
    category = ('perfect' if all(ok) else 'inverted' if not any(ok) else
                'constant' if a == b == c == d else 'request_only' if a == b and c == d else
                'policy_only' if a == c and b == d else 'one_exception')
    result = Counter(squares=1, correct=sum(ok), calls=4)
    result[category] = 1
    for axis, edges in EDGES.items():
        result[axis + '_flip'] = sum(values[i] != values[j] for i, j in edges)
        result[axis + '_right'] = sum(ok[i] and ok[j] for i, j in edges)
        result[axis + '_wrong'] = sum(not ok[i] and not ok[j] for i, j in edges)
    return result


def summarize(row, view):
    remaining = {key for key in row if key.endswith('.' + view)}
    if len(remaining) != 32:
        raise ValueError('Expected a complete localized rendering')
    counts = Counter()
    while remaining:
        anchor = min(remaining)
        group = list(orbit(anchor))
        if len(set(group)) != 4 or not remaining.issuperset(group):
            raise ValueError('Missing or overlapping exchange cell')
        remaining.difference_update(group)
        counts.update(classify([row[key] for key in group], target(anchor)))
    return counts


def analyze():
    data = archive.protocol()
    local, external = [data['codes'][k] for k in ('local', 'external')]
    checks = verify_rendering()
    result = {}
    for view in archive.VIEWS:
        counts = {'all': Counter()}
        for group, hist in data['patterns'].items():
            counts[group] = Counter()
            for bits, n in hist.items():
                if len(bits) != 64 or not set(bits) <= {local, external}:
                    raise ValueError('Only the original complete binary archive is supported')
                row = {name: bit == local for name, bit in zip(data['order'], bits)}
                for key, total in summarize(row, view).items():
                    counts[group][key] += n * total
            counts['all'].update(counts[group])
        for c in counts.values():
            if (c['both_flip'] != 2 * (c['request_only'] + c['policy_only']) + c['one_exception']
                    or c['request_flip'] - c['policy_flip'] != 2 * (c['request_only'] - c['policy_only'])
                    or c['correct'] != 2 * c['both_right'] + c['both_flip']):
                raise ValueError('Inconsistent exchange partition')
        result[view] = counts
    return dict(source=archive.QWEN, rendering_checks=checks, views=result)


if __name__ == '__main__':
    print(json.dumps(analyze(), sort_keys=True))
