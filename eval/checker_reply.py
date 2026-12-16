"""Closed, text-free outcomes for future offline policy probes (not the gateway).

A malformed reply is an observation, not a route. Model/runtime exceptions are
not replies: let the runner stop on those rather than counting them as decisions.
"""
from __future__ import annotations

import json
from enum import Enum

from eval import probe_policy as policy


class Outcome(Enum):
    LOCAL = 'local'
    EXTERNAL = 'external'
    EMPTY = 'empty'
    INVALID_JSON = 'invalid_json'
    NOT_OBJECT = 'not_object'
    DUPLICATE_KEY = 'duplicate_key'
    WRONG_KEYS = 'wrong_keys'
    WRONG_ORDER = 'wrong_order'
    WRONG_TYPE = 'wrong_type'

    @property
    def valid(self):
        return self in (Outcome.LOCAL, Outcome.EXTERNAL)

    def __bool__(self):
        raise TypeError('Compare the outcome explicitly; errors are not routing decisions')


class _Pairs(list):
    """Preserve object boundaries, key order and duplicates, distinct from arrays."""


def _reject_constant(_):
    raise ValueError('Non-JSON number')


def parse_reply(raw: str, order: str = 'decision') -> Outcome:
    expected = policy.ORDERS[order]
    if not isinstance(raw, str):
        raise TypeError('Expected the text returned by the local checker')
    if not raw.strip():
        return Outcome.EMPTY
    try:
        pairs = json.loads(raw, object_pairs_hook=_Pairs, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return Outcome.INVALID_JSON
    if not isinstance(pairs, _Pairs):
        return Outcome.NOT_OBJECT
    keys = tuple(key for key, _ in pairs)
    if len(set(keys)) != len(keys):
        return Outcome.DUPLICATE_KEY
    if set(keys) != set(expected):
        return Outcome.WRONG_KEYS
    if keys != expected:
        return Outcome.WRONG_ORDER
    fields = dict(pairs)
    if type(fields['violates']) is not bool or not all(
            isinstance(fields[k], str) for k in ('category', 'reason')):
        return Outcome.WRONG_TYPE
    return Outcome.LOCAL if fields['violates'] else Outcome.EXTERNAL


def check(path: str, item: policy.Input, condition: str = 'full_decision') -> Outcome:
    """Use the frozen probe's model call, changing only how replies are recorded."""
    if condition not in policy.CONDITIONS:
        raise ValueError('Unknown checker condition')
    view, order = condition.split('_')
    system, schema = policy.specification(order)
    raw = policy.local_llm._chat(path, system + item.policy, f'<<<\n{getattr(item, view)}\n>>>',
                                 max_tokens=200, schema=schema)
    return parse_reply(raw, order)
