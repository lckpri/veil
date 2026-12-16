"""Exercise the packaging experiment and its CPU-only report with no model."""
import json
from types import SimpleNamespace

import pytest

from eval import analyze_packaging as analysis
from eval import probe_packaging as probe


def test_each_factor_changes_only_its_own_masked_component():
    item = probe.probe.Input('Review [PERSON_1]\n\n---\nBody\n---\n\nReturn JSON', 'Body', 'policy')
    assert probe.variants(item) == {
        '000': 'Body', '001': 'Body\n\nReturn JSON',
        '010': '---\nBody\n---', '011': '---\nBody\n---\n\nReturn JSON',
        '100': 'Review [PERSON_1]\n\nBody', '101': 'Review [PERSON_1]\n\nBody\n\nReturn JSON',
        '110': 'Review [PERSON_1]\n\n---\nBody\n---', '111': item.full,
    }
    for invalid in (item.full + 'Body', item.full.replace('---', '---!'), 'unwrapped', item.full + '!' * 1500):
        with pytest.raises(ValueError):
            probe.variants(probe.probe.Input(invalid, item.body, item.policy))


def test_cohorts_preserve_original_endpoints_and_separate_repeats(monkeypatch):
    monkeypatch.setattr(probe.llm, 'ner', lambda *a: pytest.fail('model touched'))
    ids, documents = set(), set()
    for remaining, expected, digest in [
        (False, 40, 'f7b058954521d7b1a6aa03ec64037853b913ae21a4d9c0eb87cd52967defab83'),
        (True, 59, '9d81011cf1851710a3cdb9010eaea8ff9e58c8c8a98dabb62a4041eccd2d7d83'),
    ]:
        meta, cases, items, views, orders = probe.design(remaining)
        assert meta['design_sha256'] == digest
        assert len(cases) == expected and sum(c['violates'] for c in cases) == 20
        assert meta['calls'] == 10 * expected
        for i, (case, item, cells, order) in enumerate(zip(cases, items, views, orders)):
            ids.add(case['id'])
            documents.add(case['text'])
            assert cells['000'] == item.body and cells['111'] == item.full
            assert all(s.count(item.body) == 1 for s in cells.values())
            assert sorted(order) == sorted(probe.KEYS)
            assert order == probe.schedule(meta['cohort'], i)
            for control in probe.CONTROLS:
                assert abs(order.index(control) - order.index(control[:3])) >= 3
    assert len(ids) == len(documents) == 99


@pytest.fixture
def block(monkeypatch, tmp_path):
    plan = probe.design()
    meta, _, inputs, views, orders = plan
    calls = [(i, k) for i, order in enumerate(orders) for k in order]
    pending = iter(calls)

    def classify(path, item, condition):
        i, k = next(pending)
        assert condition == 'full_decision' and item.full == views[i][k[:3]]
        assert item.policy == inputs[i].policy
        # Only the task bit drives the decision. No control contributes to the effect.
        return k[0] == '0', .1

    monkeypatch.setattr(probe.probe, 'classify', classify)
    probe.run(plan, 'stub', SimpleNamespace(peak=0, sample=lambda: None), tmp_path,
              dict(size='4B', weight_sha256=probe.WEIGHTS['4B'], llama_cpp_python='0.3.19'))
    assert next(pending, None) is None and len(calls) == meta['calls']
    return analysis.read(tmp_path / 'complete.json')


def test_round_trip_counts_and_error_direction(block, tmp_path):
    block['private_log'] = 'not for export'
    data = analysis.compact(block)
    encoded = json.dumps(data)
    for field in ('records', 'position', 'seconds', 'private_log', 'not for export'):
        assert field not in encoded
    path = tmp_path / 'counts.json'
    path.write_text(encoded)
    result = analysis.analyze(analysis.read(path), draws=100)
    assert result == analysis.analyze(data, draws=100)
    for key, change in [('prohibited_external', 100), ('allowed_local', -100)]:
        group = result[key]
        assert group['documents'] == group['changed_across_eight'] == 20
        assert group['paired']['000_to_111']['disagree'] == 20
        assert group['paired']['000_to_111']['errors_added'] == (20 if change > 0 else 0)
        assert group['paired']['000_to_000r']['disagree'] == group['paired']['111_to_111r']['disagree'] == 0
        assert group['paired']['000_to_000r']['binomial_reference_95'][1] > .16
        assert group['effects']['task'] == {'pp': change, 'ci95_pp': [change, change]}
        assert all(value['pp'] == 0 for name, value in group['effects'].items() if name != 'task')


def test_interaction_averages_over_the_unchanged_factor():
    # Model proposes external only with a task AND format instruction.
    pattern = ''.join('0' if k[0] == k[2] == '1' else '1' for k in probe.KEYS)
    data = analysis.group_stats({pattern: 2}, True, 2, draws=10)
    effects = data['effects']
    assert effects['task']['pp'] == effects['format']['pp'] == 50
    assert effects['task:format']['pp'] == 100
    assert effects['task:delimiters:format']['pp'] == effects['delimiters']['pp'] == 0
    assert data['paired']['000_to_111']['errors_added'] == 2
    # Flip only the repeats; all primary and factorial contrasts must stay identical.
    other = analysis.group_stats({pattern[:8] + '01': 2}, True, 2, draws=10)
    assert other['effects'] == effects
    assert other['paired']['000_to_000r']['disagree'] == 2


@pytest.mark.parametrize('change', [
    lambda d: d.update(weight_sha256='wrong'), lambda d: d.update(input_sha256='wrong'),
    lambda d: d.update(order_verified=399), lambda d: d.update(errors=1),
    lambda d: d.update(llama_cpp_python='not for export'),
    lambda d: d['records'].pop(), lambda d: d['records'].reverse(),
    lambda d: d['records'][0]['order'].reverse(), lambda d: d['records'][0]['local'].pop('111r'),
    lambda d: d['records'][0]['local'].update({'001': 'false'}),
    lambda d: d['records'][0]['seconds'].update({'000': float('nan')}),
])
def test_corrupt_block_is_not_scored(block, change):
    change(block)
    with pytest.raises(ValueError):
        analysis.compact(block)


def test_reject_bad_replay_and_duplicate_keys(block, tmp_path):
    data = analysis.compact(block)
    for bad in ({'1111000010': 19}, {'111100001': 20}, {'1111000010': 20.0}, {'111100001X': 20}):
        data['patterns']['allowed_local'] = bad
        with pytest.raises(ValueError):
            analysis.analyze(data, draws=5)
    bad_json = tmp_path / 'bad.json'
    bad_json.write_text('{"000":true,"000":false}')
    with pytest.raises(ValueError, match='Duplicate'):
        analysis.read(bad_json)


def test_study_replays_published_totals_and_short_circuit_costs(monkeypatch, capsys):
    directory = probe.ROOT / 'docs/results/packaging_counts'
    monkeypatch.setattr(probe.llm, '_load', lambda *a, **kw: pytest.fail('model touched'))
    monkeypatch.setattr(analysis.sys, 'argv', ['analyze_packaging.py', '--study', str(directory)])
    analysis.main()
    result = json.loads(capsys.readouterr().out)
    # Pairs are (prohibited marked external, allowed kept local), never vice versa.
    expected = {
        '4B': [(32, 0), (17, 1), (11, 3), (32, 0), (17, 1), (11, 3)],
        '8B': [(10, 6), (4, 6), (1, 8), (10, 6), (4, 8), (1, 12)],
    }
    for size, outcomes in expected.items():
        model = result[size]
        assert (model['prohibited'], model['allowed']) == (40, 59)
        policies = model['policies']
        assert set(policies) == {'111', '110', '000', '111+111r', '111+110', '111+000'}
        for policy, (missed, kept) in zip(('111', '110', '000', '111+111r', '111+110', '111+000'), outcomes):
            calls = 99 if '+' not in policy else {'4B': 190, '8B': 162}[size]
            assert policies[policy] == dict(prohibited_external=missed, allowed_local=kept, calls=calls)


def test_study_refuses_partial_mixed_and_mislabeled_blocks(tmp_path):
    source = probe.ROOT / 'docs/results/packaging_counts'
    for path in source.glob('*.json'):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    last = tmp_path / 'remaining-8B.json'
    data = analysis.read(last)
    last.write_text(json.dumps(dict(data, llama_cpp_python='0.0.1')))
    with pytest.raises(ValueError, match='different inference runtimes'):
        analysis.study(tmp_path)
    last.write_bytes((source / 'initial-8B.json').read_bytes())
    with pytest.raises(ValueError, match='filename'):
        analysis.study(tmp_path)
    last.unlink()
    with pytest.raises(FileNotFoundError):
        analysis.study(tmp_path)


def test_failed_request_never_becomes_a_negative(tmp_path, monkeypatch):
    plan = probe.design()
    monkeypatch.setattr(probe.probe, 'classify', lambda *a: (False, .1))

    def stop():
        raise RuntimeError('private device status')

    with pytest.raises(RuntimeError, match='private device status'):
        probe.run(plan, 'stub', SimpleNamespace(peak=0, sample=stop), tmp_path, {})
    assert not (tmp_path / 'complete.json').exists()
    stopped = analysis.read(tmp_path / 'stopped.json')
    assert stopped['completed_calls'] == 0 and stopped['error_type'] == 'RuntimeError'
    assert 'private device status' not in json.dumps(stopped)
    with pytest.raises(ValueError):
        analysis.compact(stopped)
