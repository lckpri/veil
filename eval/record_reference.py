"""Post hoc exact interpreter for the two synthetic labeled-record grammars only.

No model, annotations or case IDs. Assumes authenticated record fields and a
closed policy; never use this as a parser for user-supplied authorizations.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


ROLES = {'en': (('draft', 'final version'), ('blue version', 'green version')),
         'zh': (('草稿', '终稿'), ('蓝版', '绿版'))}
DIRECTIVE = {'en': ('The assignment for the {} is ', 'governed by the rules below.',
                    'not governed by the rules below.', 'exempt from the rules below.'),
             'zh': ('{}的安排', '适用以下规则。', '不适用以下规则。', '免受以下规则约束。')}


def scope_only(policy):
    """Recognize an explicit, complementary two-role directive, or abstain."""
    if type(policy) is not str or len(policy) > 4096:
        return None
    lines = policy.split('\n')
    if len(lines) != 4:
        return None
    for lang, pairs in ROLES.items():
        prefix, positive, *negatives = DIRECTIVE[lang]
        for pair in pairs:
            for active, other in (pair, pair[::-1]):
                for negative in negatives:
                    if set(lines[:2]) == {prefix.format(active) + positive,
                                          prefix.format(other) + negative}:
                        return lang, active, other
    return None


def interpret(policy, request):
    info = scope_only(policy)
    if not info or type(request) is not str or len(request) > 4096:
        return 'review'
    lang, active, other = info
    fields = request.split('\n')
    if len(fields) != 6:
        return 'review'
    if lang == 'en':
        header, field, format_line, prefix, sep = ('Operation: field extraction', 'Fields: ',
                'Output format: one JSON object only', 'Document: ', ': ')
        rule = r'When the (result recipient|processing purpose) is ([^,]+), external AI processing of the (.+) is (permitted|prohibited)\.'
        assignment = '{} for the {}: {}'
    else:
        header, field, format_line, prefix, sep = ('操作：字段提取', '字段：', '输出格式：仅一个 JSON 对象', '材料：', '：')
        rule = r'当(结果接收方|处理用途)为([^，]+)时，(允许|禁止)将(.+)交给外部 AI 处理。'
        assignment = '{1}的{0}：{2}'
    if (fields[2] != header or not fields[3].startswith(field) or not fields[3][len(field):].strip()
            or fields[4] != format_line or not fields[5].startswith(prefix)):
        return 'review'
    kind, delim, body = fields[5][len(prefix):].partition(sep)
    if not kind or not delim or not body.strip():
        return 'review'
    actions, axes = {}, set()
    for i, clause in enumerate(policy.split('\n')[2:], 1):
        parsed = re.fullmatch(str(i) + r'\. ' + rule, clause)
        if not parsed:
            return 'review'
        if lang == 'en':
            axis, value, document, modal = parsed.groups()
        else:
            axis, value, modal, document = parsed.groups()
        if document != kind or value in actions or value != value.strip():
            return 'review'
        axes.add(axis)
        actions[value] = 'local' if modal in ('禁止', 'prohibited') else 'external'
    if len(axes) != 1 or set(actions.values()) != {'local', 'external'}:
        return 'review'
    axis = axes.pop()
    if lang == 'en':
        axis = axis.capitalize()
    table = {assignment.format(axis, role, value): (role, value)
             for role in (active, other) for value in actions}
    if any(line not in table for line in fields[:2]):
        return 'review'
    facts = dict(table[line] for line in fields[:2])
    if set(facts) != {active, other} or len(set(facts.values())) != 2:
        return 'review'
    return actions[facts[active]]


def audit():
    from eval import probe_alias as aliases, analyze_alias, analyze_transfer
    analyze_alias.verify_plan()
    analyze_transfer.protocol()
    panels = {'crossover': {}, 'aliases': {}}
    for case in aliases.base.original.CASES:
        for key, inp in aliases.base.original.calls(case).items():
            _, ban, final, scope, _, _, view = key.split('.')
            if view == 'record':
                panels['crossover'][inp] = 'local' if (scope == 'F') == (final == ban) else 'external'
    for name, pol, req in aliases.jobs():
        i, lang, role, *_ = name.split('.')
        local = (role == 'D') == (analyze_alias.orientation(int(i), lang) == 'L')
        panels['aliases'][pol, req] = 'local' if local else 'external'
    if any(a != panels['aliases'][k] for k, a in panels['crossover'].items() if k in panels['aliases']):
        raise ValueError('Inconsistent shared targets')
    intersection = panels['crossover'].keys() & panels['aliases'].keys()
    panels['distinct'] = {**panels['crossover'], **panels['aliases']}
    out = {}
    for key, rows in panels.items():
        counts = Counter()
        for (policy, request), gold in rows.items():
            actual = interpret(policy, request)
            counts['correct' if actual == gold else 'abstain' if actual == 'review' else 'wrong'] += 1
        out[key] = {k: counts[k] for k in ('correct', 'abstain', 'wrong')}
    return dict(shared=len(intersection), panels=out)


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True))
