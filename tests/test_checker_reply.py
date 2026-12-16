"""No raw model answer, generated key or exception text in the result schema."""
import json

import pytest

from eval import checker_reply as reply
from eval import probe_policy as original
from eval.checker_reply import Outcome


@pytest.mark.parametrize('raw,expected', [
    ('  \n', Outcome.EMPTY),
    ('{"violates":false,"category":"private', Outcome.INVALID_JSON),
    ('{"violates":NaN}', Outcome.INVALID_JSON),
    ('[["violates",false],["category",""],["reason",""]]', Outcome.NOT_OBJECT),
    ('null', Outcome.NOT_OBJECT),
    ('{"violates":false,"violates":true,"category":"","reason":""}', Outcome.DUPLICATE_KEY),
    ('{"private":false,"category":"","reason":""}', Outcome.WRONG_KEYS),
    ('{"category":"","reason":""}', Outcome.WRONG_KEYS),
    ('{"reason":"","category":"","violates":false}', Outcome.WRONG_ORDER),
    ('{"violates":0,"category":"","reason":""}', Outcome.WRONG_TYPE),
    ('{"violates":false,"category":{},"reason":""}', Outcome.WRONG_TYPE),
    ('{"violates":true,"category":"private","reason":["private"]}', Outcome.WRONG_TYPE),
])
def test_malformed_reply_has_a_fixed_code_but_no_decision(raw, expected, monkeypatch, capsys):
    monkeypatch.setattr(original.local_llm, '_chat', lambda *a, **kw: raw)
    item = original.Input('private', 'body', 'policy')
    outcome = reply.check('stub', item)
    assert outcome is expected and not outcome.valid
    assert 'private' not in json.dumps(outcome.value)
    assert capsys.readouterr() == ('', '')
    with pytest.raises(TypeError, match='explicitly'):
        bool(outcome)
    with pytest.raises(RuntimeError, match='Unusable'):
        original.classify('stub', item, 'full_decision')


@pytest.mark.parametrize('condition', original.CONDITIONS)
@pytest.mark.parametrize('violates', [True, False])
def test_same_model_arguments_and_verdict_as_frozen_probe(monkeypatch, condition, violates):
    calls = []
    fields = dict(violates=violates, category='private', reason='private')
    order = condition.split('_')[1]

    def fake(*args, **kwargs):
        calls.append((args, json.dumps(kwargs)))  # schema order matters
        return json.dumps({k: fields[k] for k in original.ORDERS[order]})

    monkeypatch.setattr(original.local_llm, '_chat', fake)
    item = original.Input('request', 'body', 'policy')
    decision, _ = original.classify('stub', item, condition)
    outcome = reply.check('stub', item, condition)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert outcome.valid and outcome is (Outcome.LOCAL if decision else Outcome.EXTERNAL)
    assert outcome.value in ('local', 'external')


def test_programming_and_runtime_errors_are_not_malformed_replies(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError('offline')

    monkeypatch.setattr(original.local_llm, '_chat', unavailable)
    item = original.Input('request', 'body', 'policy')
    with pytest.raises(RuntimeError, match='offline'):
        reply.check('stub', item)
    with pytest.raises(ValueError, match='condition'):
        reply.check('stub', item, 'policy_decision')
    with pytest.raises(TypeError):
        reply.parse_reply(None)
