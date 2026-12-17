"""How robust is putting the governed field first to policy-reader errors?

Descriptive counterfactuals on a frozen Qwen archive. No model calls. No case
matching across archives. The two-line reader is a closed-schema control only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_transfer as archive, probe_scope as design

VIEWS = ('prose', 'record')
ROLES = ('D', 'F')
ORDERS = ('DF', 'FD')
ERRORS = ('false_external', 'false_local')


def directive_role(directive):
    """Read ONLY an authenticated, isolated directive. Not a general policy parser."""
    if type(directive) is not str:
        return None
    lines = directive.split('\n')
    if len(lines) != 2:
        return None
    phrases = (
        ({'D': '草稿的安排', 'F': '终稿的安排'}, '适用以下规则。', '不适用以下规则。'),
        ({'D': 'The assignment for the draft is ', 'F': 'The assignment for the final version is '},
         'governed by the rules below.', 'not governed by the rules below.'),
    )
    for names, yes, no in phrases:
        for active, inactive in ORDERS:
            if set(lines) == {names[active] + yes, names[inactive] + no}:
                return active
    return None


def inventory():
    """Verify the allowed error units from inputs alone, before projecting outcomes."""
    policies, directives = set(), {}
    for case in design.CASES:
        generated = design.calls(case)
        for lang, ban, governed, mentions in product(design.LANGS, '01', ROLES, ORDERS):
            key = (lang, governed, mentions)
            group = {generated['.'.join((lang, ban, assignment, governed, mentions, order, view))][0]
                     for assignment, order, view in product('01', ORDERS, VIEWS)}
            if len(group) != 1 or policies.intersection(group):
                raise ValueError('Policy is not a unique shared unit across assignments and renderings')
            policy, = group
            policies.add(policy)
            directive = '\n'.join(policy.split('\n')[:2])
            if directives.setdefault(key, directive) != directive:
                raise ValueError('Expected one directive per language, scope and mention order')
    if len(policies) != 160 or len(set(directives.values())) != len(directives) or len(directives) != 8:
        raise ValueError('Unexpected selector input cardinality')
    # Never fall through to a guessed role on an unrecognized directive.
    predicted = {k: directive_role(text) for k, text in directives.items()}
    if any(v not in ROLES for v in predicted.values()):
        raise ValueError('Control abstains: this archive requires complete binary choices')
    return len(policies), predicted


def units():
    """Each anonymous unit contains both possible orderings of two assignments.

    A wrong role choice must affect the two assignments and both renderings
    together. A histogram count cannot identify a case or join languages.
    """
    data = archive.protocol()
    result = []
    for group, patterns in data['patterns'].items():
        language = group.split('.')[0]
        for bits, count in patterns.items():
            if len(bits) != 64 or not set(bits) <= {data['codes'][k] for k in ('local', 'external')}:
                raise ValueError('Requires the complete binary scope archive')
            decisions = {k: b == data['codes']['local'] for k, b in zip(data['order'], bits)}
            for ban, governed, mentions in product('01', ROLES, ORDERS):
                response = {}
                for view, first in product(VIEWS, ROLES):
                    order = 'DF' if first == 'D' else 'FD'
                    # Each policy has precisely one prohibited and one allowed assignment.
                    denied = ban if governed == 'F' else str(1 - int(ban))
                    allowed = str(1 - int(denied))
                    locked = [decisions['.'.join((ban, final, governed, mentions, order, view))]
                              for final in (denied, allowed)]
                    response[view, first] = (int(not locked[0]), int(locked[1]))
                result.extend([((language, governed, mentions), response)] * count)
    if len(result) != 160 or set(Counter(k for k, _ in result).values()) != {20}:
        raise ValueError('Unbalanced policy group sizes')
    return result


def evaluate(rows, view, choose):
    totals = Counter(policies=0, wrong_role=0, false_external=0, false_local=0, both_correct=0)
    for key, responses in rows:
        first = choose(key)
        if first not in ROLES:
            raise ValueError('Unknown is not a binary ordering')
        fe, fl = responses[view, first]
        totals.update(policies=1, wrong_role=int(first != key[1]), false_external=fe,
                      false_local=fl, both_correct=int(not (fe or fl)))
    return dict(totals)


def bounds(deltas, k):
    """Sharp marginal changes for exactly k wrong units of a fixed size."""
    if type(k) is not int or not 0 <= k <= len(deltas):
        raise ValueError('Wrong error budget')
    return [sum(sorted(deltas)[:k]), sum(sorted(deltas, reverse=True)[:k])]


def robustness(rows, view, fixed, by_directive):
    # Deltas are costs under the opposite order minus those under the correct one.
    # Keep joint vectors for grouping; marginal extrema need not occur together.
    changes = defaultdict(Counter)
    for i, (key, responses) in enumerate(rows):
        right = key[1]
        wrong = 'D' if right == 'F' else 'F'
        for j, error in enumerate(ERRORS):
            changes[key if by_directive else i][error] += responses[view, wrong][j] - responses[view, right][j]
    n = len(changes)
    baseline = fixed['governed_first']
    targets = {e: min(fixed[order][e] for order in ORDERS) for e in ERRORS}
    # A policy-independent uniform mistake fraction gives a linear interpolation
    # in expectation. This is NOT the worst case over selectors at that accuracy.
    uniform_ties, curves = {}, {}
    for error in ERRORS:
        deltas = [d[error] for d in changes.values()]
        if sum(deltas) != fixed['governed_last'][error] - baseline[error]:
            raise ValueError('Inconsistent cost changes')
        uniform_ties[error] = ((targets[error] - baseline[error]) / sum(deltas)
                               if sum(deltas) > 0 else None)
        curves[error] = [[baseline[error] + v for v in bounds(deltas, k)] for k in range(n + 1)]
    first_loss = next((k for k in range(n + 1) if any(
        curves[e][k][1] >= targets[e] for e in ERRORS)), None)
    return dict(units=n, policies_per_unit=len(rows) // n, targets=targets,
                uniform_tie_fractions=uniform_ties, first_possible_tie_or_loss=first_loss,
                max_guaranteed_wrong_units=n if first_loss is None else first_loss - 1,
                marginal_ranges=curves)


def joint_counts(rows, report):
    """Enumerate shared decisions, not products of separate marginal optima."""
    directives = sorted({k for k, _ in rows})
    if len(directives) != 8:
        raise ValueError('Expected exactly eight distinct directives')
    bins = [dict(wrong_directives=k, selectors=0, prose=0, record=0, both=0)
            for k in range(len(directives) + 1)]
    for roles in product(ROLES, repeat=len(directives)):
        mapping = dict(zip(directives, roles))
        wrong = sum(role != key[1] for key, role in mapping.items())
        bucket = bins[wrong]
        bucket['selectors'] += 1
        passed = []
        for view in VIEWS:
            totals = evaluate(rows, view, mapping.__getitem__)
            target = report[view]['directive']['targets']
            success = all(totals[e] < target[e] for e in ERRORS)
            bucket[view] += int(success)
            passed.append(success)
        bucket['both'] += int(all(passed))
    return bins


def analyze():
    n, control = inventory()
    rows = units()
    if len(rows) != n or set(control) != {key for key, _ in rows}:
        raise ValueError('Selector action space does not match historical groups')
    policies = {'DF': lambda _: 'D', 'FD': lambda _: 'F',
                'governed_first': lambda k: k[1],
                'governed_last': lambda k: 'F' if k[1] == 'D' else 'D',
                'mentioned_first': lambda k: k[2][0], 'mentioned_last': lambda k: k[2][1],
                'directive_reader': control.__getitem__}
    report = {}
    for view in VIEWS:
        fixed = {name: evaluate(rows, view, fn) for name, fn in policies.items()}
        report[view] = dict(fixed=fixed, policy=robustness(rows, view, fixed, False),
                            directive=robustness(rows, view, fixed, True))
    return dict(source=archive.QWEN, policies=n, directives=len(control), views=report,
                joint=joint_counts(rows, report))


if __name__ == '__main__':
    print(json.dumps(analyze(), sort_keys=True, allow_nan=False))
