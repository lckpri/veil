"""Does a four-call rule match survive other coordinates of the old scope grid?"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_transfer as archive

# Vertex bits are switch-ban, swap-assignments, reverse-mention-order.
AXES = ('ban', 'assignment', 'mention')
RULES = ('first', 'last', 'scope', 'opposite', 'draft', 'final')
MASKS = {i: '+'.join(k for j, k in enumerate(AXES) if i & (1 << j)) for i in range(1, 8)}


def labels(ban, final):
    # True means the checker proposes local. These are predictions, not correctness bits.
    draft = ban != final
    return {'first': (draft, not draft) * 2, 'last': (not draft, draft) * 2,
            'scope': (draft, draft, not draft, not draft),
            'opposite': (not draft, not draft, draft, draft),
            'draft': (draft,) * 4, 'final': (not draft,) * 4}


def cubes(view):
    data = archive.protocol()
    if view not in archive.VIEWS:
        raise ValueError('Unknown rendering')
    local, external = (data['codes'][k] for k in ('local', 'external'))
    for hist in data['patterns'].values():
        for bits, n in hist.items():
            if len(bits) != 64 or not set(bits) <= {local, external}:
                raise ValueError('Complete binary scope decisions required')
            obs = dict(zip(data['order'], bits))
            signatures = []
            for i in range(8):
                ban, final = str(i & 1), str((i >> 1) & 1)
                mention = 'FD' if i & 4 else 'DF'
                values = tuple(obs['.'.join((ban, final, role, mention, order, view))] == local
                               for role, order in product('DF', ('DF', 'FD')))
                matches = [r for r, expected in labels(ban, final).items() if values == expected]
                if len(matches) > 1:
                    raise ValueError('Ambiguous rule match')
                signatures.append(matches[0] if matches else 'other')
            for _ in range(n):
                yield tuple(signatures)


def material_paths(signatures, rule):
    """Count matched starts, not independent paths. Ban and assignment commute."""
    result = Counter(starts=0, endpoint=0, neither=0, ban_only=0, assignment_only=0, both=0)
    orientation = Counter(draft=0, final=0)
    for cube in signatures:
        for i, status in enumerate(cube):
            if status != rule:
                continue
            result['starts'] += 1
            # When the two low bits differ, the draft carries the banned value.
            orientation['draft' if (i & 3) in (1, 2) else 'final'] += 1
            if cube[i ^ 3] != rule:
                continue
            result['endpoint'] += 1
            ban, assignment = cube[i ^ 1] == rule, cube[i ^ 2] == rule
            category = ('both' if ban and assignment else 'ban_only' if ban else
                        'assignment_only' if assignment else 'neither')
            result[category] += 1
    if (result['neither'] % 2 or result['both'] % 4
            or result['ban_only'] != result['assignment_only']
            or sum(result[k] for k in ('neither', 'both', 'ban_only', 'assignment_only')) != result['endpoint']):
        raise ValueError('Inconsistent paths')
    return dict(result, banned_role=dict(orientation))


def profile(signatures, rule):
    if rule not in RULES or not signatures:
        raise ValueError('Expected a nonempty collection and a known rule')
    hist, edges, faces = Counter(), Counter(), Counter()
    for cube in signatures:
        if len(cube) != 8 or any(s not in RULES + ('other',) for s in cube):
            raise ValueError('Invalid cube')
        hits = {i for i, v in enumerate(cube) if v == rule}
        hist[len(hits)] += 1
        for mask in MASKS:
            # Count the two endpoints together once. A diagonal toggles all
            # specified bits at once, not every intermediate vertex on a path.
            edges[mask] += sum(i < (i ^ mask) and (i ^ mask) in hits for i in hits)
        for fixed in (0, 4):
            faces[len(hits & set(range(fixed, fixed + 4)))] += 1
    total = sum(n * k for k, n in hist.items())
    pairs = sum(n * k * (k - 1) // 2 for k, n in hist.items())
    if pairs != sum(edges.values()) or total != sum(k * n for k, n in faces.items()):
        raise ValueError('Inconsistent cube incidence')
    # At fixed within-source hit counts, each unordered pair has one of
    # seven nonzero XOR masks. Uniform relabeling gives the same reference
    # for each mask. This is accounting, not a randomization assumption.
    paths = material_paths(signatures, rule)
    if paths['both'] != 4 * faces[4] or paths['endpoint'] != 2 * edges[3]:
        raise ValueError('Endpoint or complete-face mismatch')
    return dict(squares=8 * len(signatures), hits=total, material_paths=paths,
                localized_hits=[hist[i] for i in range(9)],
                fixed_mention_hits=[faces[i] for i in range(5)],
                pairs_per_mask=4 * len(signatures),
                both={name: edges[i] for i, name in MASKS.items()},
                directed_retained={name: 2 * edges[i] for i, name in MASKS.items()},
                mean_both_over_masks=str(Fraction(pairs, 7)),
                single_side_only={name: total - 2 * edges[i] for i, name in MASKS.items()})


def analyze():
    report = {}
    for view in archive.VIEWS:
        signatures = list(cubes(view))
        if len(signatures) != 20:
            raise ValueError('Unexpected localized-source count')
        report[view] = {rule: profile(signatures, rule) for rule in RULES}
    return report


if __name__ == '__main__':
    print(json.dumps(analyze(), sort_keys=True))
