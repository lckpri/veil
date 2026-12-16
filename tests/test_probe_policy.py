"""Protocol checks use fixed synthetic inputs and a fake classifier, never CUDA."""
import json
from types import SimpleNamespace

import pytest

from eval import probe_policy as probe


def test_probe_matches_fast_prompt_and_changes_only_order():
    original, schema = probe.specification('decision')
    assert original == probe.local_llm.CLS_SYSTEM
    assert schema == probe.local_llm._CLS_SCHEMA
    revised, other = probe.specification('reason')
    assert revised.partition('Output JSON:')[0] == original.partition('Output JSON:')[0]
    assert revised.endswith('\n\nPOLICY:\n')
    assert other['properties'] == schema['properties']
    assert list(other['properties']) == other['required'] == ['reason', 'category', 'violates']
    assert list(probe.local_llm._CLS_SCHEMA['properties']) == ['violates', 'category', 'reason']


def test_paired_inputs_are_fixed_and_bypass_ner(monkeypatch):
    monkeypatch.setattr(probe.local_llm, 'ner', lambda *a: pytest.fail('model touched'))
    cases = probe.bench.pick()
    inputs = probe.prepare(cases)
    assert len(inputs) == len({item.body for item in inputs}) == 40
    assert all(item.full.count(item.body) == 1 and item.policy for item in inputs)
    assert probe.manifest(cases, inputs)['input_sha256'] == 'ee9583fad4e02dfa5aa6236e0f6b8316482ee9209bbe4bc31c9143706dc9bc69'


@pytest.mark.parametrize('bad', ['{}', '{"violates":"false","category":"","reason":""}',
                                 '{"reason":"","category":"","violates":true}',
                                 '{"violates":false,"category":"","reason":"","violates":true}',
                                 'not JSON'])
def test_unusable_output_never_counts_as_a_negative(monkeypatch, bad):
    monkeypatch.setattr(probe.local_llm, '_chat', lambda *a, **kw: bad)
    with pytest.raises(RuntimeError, match='Unusable'):
        probe.classify('mock', probe.Input('x', 'y', 'z'), 'full_decision')


def test_counts_and_completed_conditions_survive_stop(tmp_path, monkeypatch):
    cases = [{'violates': True}] * 20 + [{'violates': False}] * 20
    items = [probe.Input('synthetic request', 'synthetic body', 'test policy')] * 40
    predictions = iter([True] * 2 + [False] * 38 + [True])
    monkeypatch.setattr(probe, 'classify', lambda *a: (next(predictions), .1))
    samples = iter([None] * 40 + [RuntimeError('headroom')])

    def sample():
        error = next(samples)
        if error:
            raise error

    with pytest.raises(RuntimeError, match='headroom'):
        probe.run(cases, items, 'mock', SimpleNamespace(sample=sample, peak=4000), tmp_path, {})
    assert sorted(p.name for p in tmp_path.iterdir()) == ['full_decision.json', 'stopped.json']
    text = (tmp_path / 'full_decision.json').read_text()
    assert 'synthetic' not in text and 'test policy' not in text
    summary = json.loads(text)['metrics']
    assert summary['prohibited_routed_external'] == 18 and summary['prohibited_kept_local'] == 2
    assert summary['allowed_routed_external'] == 20 and summary['allowed_kept_local'] == 0
    assert json.loads((tmp_path / 'stopped.json').read_text())['condition'] == 'body_decision'
