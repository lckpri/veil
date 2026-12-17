"""Independent checks for counterfactual pairing, closed outcomes and replay."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import analyze_invariance as one, analyze_roles as roles
from eval import probe_invariance as pilot, probe_binding as binding, probe_scope as scope
from eval.checker_reply import Outcome


DATA = Path(__file__).resolve().parents[1] / 'docs' / 'results'
DIGESTS = {
    'invariance': '569e6f0950ad476407bff28e0e51312888f0ca6d76d65a2820896233a57ecf17',
    'binding': '34c11d5f5b9893f735f5ec030a6e2e7cea2547beeb695d681738d2821ec778df',
    'scope': '0e8d5a302b723f9d149d076ae9ac1b1ddf61f830e655c83e241c0deca22a4866',
}


def load(study):
    path = DATA / (study + '_counts.json')
    assert sha256(path.read_bytes()).hexdigest() == DIGESTS[study]
    return one.read(path)


def test_design_keeps_the_same_document_and_reverses_the_correct_fact():
    assert Counter(c.domain for c in pilot.CASES) == dict.fromkeys(pilot.DOMAINS, 2)
    assert len({(c.domain, c.axis) for c in pilot.CASES}) == len(pilot.CASES) == 10
    for case, lang in product(pilot.CASES, pilot.LANGS):
        names = pilot.alternatives(case, lang)
        assert len(set(names)) == 2
        x, y = (pilot.views(case, lang, i) for i in (0, 1))
        assert x['body'] == y['body']
        for view in ('P', 'S', 'prose', 'record'):
            assert x[view].count(x['body']) == 1
            assert x[view].replace(*names) == y[view]
        assert sorted(x['P'].splitlines()) == sorted(x['S'].splitlines())
        for ban, fact in product(range(2), repeat=2):
            assert pilot.lookup(case, lang, ban, fact) == (ban == fact)
            clause = pilot.policy(case, lang, ban).splitlines()[fact]
            assert names[fact] in clause
            assert (('禁止' if lang == 'zh' else 'prohibited') in clause) == (ban == fact)


@pytest.mark.parametrize('mod,blocks,n,distinct', [(pilot, 'AB', 52, 36),
                                                  (binding, 'ABCDE', 104, 72),
                                                  (scope, 'ABCDE', 128, 128)])
def test_fixed_schedule_and_exact_repeats(mod, blocks, n, distinct):
    assert sorted(i for tag in blocks for i in mod.indices(tag)) == list(range(10))
    for case in mod.CASES:
        calls = mod.calls(case)
        assert list(calls.items()) == list(mod.calls(case).items())
        assert len(calls) == n and len(set(calls.values())) == distinct
        for key, pair in calls.items():
            if key.endswith('r'):
                assert calls[key[:-1]] == pair
                assert abs(list(calls).index(key) - list(calls).index(key[:-1])) >= 3


def test_scope_crossover_keeps_user_strings_and_only_reorders_policy_clauses():
    for case in pilot.CASES:
        before, after = binding.calls(case), scope.calls(case)
        for key, (pol, text) in after.items():
            lang, ban, final, governed, mentions, order, view = key.split('.')
            draft = '1' if final == '0' else '0'
            assert text == before['.'.join((lang, ban, final, draft, order, view))][1]
            other = '.'.join((lang, ban, final, governed, mentions[::-1], order, view))
            assert pol.splitlines()[:2] == after[other][0].splitlines()[:2][::-1]
            assert pol.splitlines()[2:] == pilot.policy(case, lang, int(ban)).splitlines()
            for role, line in zip(mentions, pol.splitlines()[:2]):
                assert (('不适用' if lang == 'zh' else 'not governed') in line) == (role != governed)
            assert roles.gold('scope', (ban, final, governed, mentions, order)) == (
                {'D': draft, 'F': final}[governed] == ban)
            assert binding.views(case, lang, int(final), 0, 'DF')['scoped'] == (
                binding.views(case, lang, int(final), 1, 'FD')['scoped'])


def test_invalid_consumed_reply_is_not_an_external_decision_or_a_retry():
    cell = (0, 0, 'P')
    first = one.source('full', cell)
    second = one.source('record', cell)
    for outcome in (Outcome.INVALID_JSON, Outcome.LOCAL):
        assert one.route('full_or_record', cell, {first: outcome}) == (outcome, (first,))
    invalid = {first: Outcome.EXTERNAL, second: Outcome.WRONG_TYPE}
    assert one.route('full_or_record', cell, invalid) == (Outcome.WRONG_TYPE, (first, second))
    obs = dict.fromkeys(one.ORDER, Outcome.EMPTY)
    score, used = one.score('full_or_body', obs)
    assert score['unresolved_allowed'] == score['unresolved_prohibited'] == 4
    assert score['fact_unresolved'] == 4 and score['fact_flips'] == score['fact_both_correct'] == 0
    assert score['calls'] == sum(used.values()) == 8


@pytest.mark.parametrize('study', ['scope', 'binding'])
def test_flipping_twice_wrong_and_invalid_are_not_successes(study):
    wrong = {c: Outcome.EXTERNAL if roles.gold(study, c) else Outcome.LOCAL for c in roles.CELLS[study]}
    score = roles.pair_stats(study, wrong)
    assert score['ban_flips'] == len(wrong) // 2 and not score['ban_correct']
    assert not score['order_flips'] and not score['order_correct']
    wrong[next(iter(wrong))] = Outcome.DUPLICATE_KEY
    score = roles.pair_stats(study, wrong)
    assert score['unresolved'] == score['order_invalid'] == score['ban_invalid'] == 1
    assert score['ban_flips'] + 1 == score['ban_pairs'] == len(wrong) // 2
    assert score['false_local'] + score['misses'] + 1 == len(wrong)


def test_pilot_gain_represents_one_underlying_observation():
    result = one.analyze(load('invariance'))
    assert result['physical_calls'] == 520 and result['requests'] == 160
    assert result['primary']['overall'] == dict(pairs=80, record=80, prose=78,
                                                 gains=2, regressions=0, delta_pp=2.5)
    assert result['unique_primary'] == dict(pairs=40, record=40, prose=39,
                                            gains=1, regressions=0, delta_pp=2.5)
    assert result['leave_out']['legal']['delta_pp'] == 0
    assert result['identical_input'] == {'both_valid': 160, 'disagree': 0}
    assert result['methods']['body']['fact_both_correct'] == 0
    assert result['methods']['full_or_body']['allowed_local'] == 23
    assert result['methods']['full_or_record']['calls'] == 239
    assert result['methods']['full']['prohibited_external'] == 0
    assert result['methods']['lookup']['all_eight'] == 20


def test_binding_order_and_conflict_are_not_confused():
    r = roles.analyze('binding', load('binding'))
    assert r['calls'] == 1040
    assert r['primary']['original']['overall'] == dict(pairs=80, baseline=61, candidate=66,
                                                        gains=9, losses=4, delta_pp=6.25)
    assert r['primary']['repeat']['overall']['baseline'] == 62
    assert r['repeats']['prose']['disagree'] == 2 and r['repeats']['record']['disagree'] == 0
    for method, expected in [('prose', (16, 8)), ('record', (12, 12))]:
        m = r['methods'][method]
        assert (m['misses'], m['false_local']) == expected
        assert m['order_flips'] == 24 and m['all_correct'] == 8
        assert r['methods'][method + '_FD']['all_correct'] == 20
        assert r['methods'][method + '_aligned']['misses'] + r['methods'][method + '_conflict']['misses'] == expected[0]
    assert r['methods']['canonical_DF']['order_flips'] == 0
    assert r['methods']['canonical_DF']['order_correct'] == 136


def test_scope_role_names_never_collide_with_blocks():
    bundle = load('scope')
    report = roles.analyze('scope', bundle)
    assert report['calls'] == 1280
    assert report['primary']['record']['role:D']['pairs'] == 80
    assert bundle['by_domain']['hr']['record']['pairs'] == 32
    assert report['primary']['record']['role:D']['candidate'] == 34
    assert report['primary']['record']['role:F']['candidate'] == 74
    for view, (left, right, gains, losses) in [('prose', (24, 83, 63, 4)), ('record', (15, 108, 94, 1))]:
        cut = report['primary'][view]
        assert [cut['overall'][k] for k in ('baseline', 'candidate', 'gains', 'losses')] == [left, right, gains, losses]
        assert [v['pairs'] for k, v in cut.items() if k != 'overall'] == [80] * 8
        for a, b in [('role:D', 'role:F'), ('policy:DF', 'policy:FD'), ('zh', 'en'), ('recipient', 'purpose')]:
            for key in ('baseline', 'candidate', 'pairs', 'gains', 'losses'):
                assert cut[a][key] + cut[b][key] == cut['overall'][key]
        assert all(v['pairs'] == 128 and v['delta_pp'] > 0 for v in report['leave_out'][view].values())
        assert report['user_lengths'][view] == dict(pairs=320, mismatches=0)
        for strategy in ('DF', 'FD', 'first', 'last'):
            method = view + '_' + strategy
            pairs = report['posthoc_scope'][method]
            totals = report['methods'][method]
            assert pairs['pairs'] == 160 and totals['requests'] == 320
            assert pairs['D_misses'] + pairs['F_misses'] == totals['misses']
            assert pairs['D_false_local'] + pairs['F_false_local'] == totals['false_local']
            if strategy in ('DF', 'FD'):
                assert pairs['correct'] == totals['scope_correct']
            else:
                assert 'scope_correct' not in totals


@pytest.mark.parametrize('study', ['invariance', 'binding', 'scope'])
def test_corrupt_aggregate_rejected(study):
    b = load(study)
    run = one.analyze if study == 'invariance' else lambda d: roles.analyze(study, d)
    for mutation in (lambda d: d.update(registration='unverified'), lambda d: d['order'].reverse(),
                     lambda d: d['by_domain'].pop('legal'), lambda d: d.update(free_text='unreviewed'),
                     lambda d: d['patterns'].pop('zh.recipient'),
                     lambda d: d['patterns']['zh.purpose'].update({'0' * len(d['order']): True})):
        bad = deepcopy(b)
        mutation(bad)
        with pytest.raises(ValueError):
            run(bad)


@pytest.mark.parametrize('study,mod,blocks', [('invariance', pilot, 'AB'),
                                              ('binding', binding, 'ABCDE'), ('scope', scope, 'ABCDE')])
def test_offline_producer_to_replay_including_invalid_replies(study, mod, blocks, tmp_path, monkeypatch):
    mock = SimpleNamespace(tokenize=lambda raw, **kw: list(raw))
    guard = SimpleNamespace(peak=5000, sample=lambda: None)
    monkeypatch.setattr(mod.checker, 'check', lambda *args: Outcome.WRONG_KEYS)
    meta = mod.manifest()
    for tag in blocks:
        directory = tmp_path / tag
        directory.mkdir()
        mod.run(tag, 'stub', mock, guard, directory, meta)
    raw = one.raw if mod is pilot else lambda p: roles.raw(study, p)
    data = raw(tmp_path)
    result = one.analyze(data) if mod is pilot else roles.analyze(study, data)
    assert result.get('physical_outcomes', result.get('outcomes')) == {'wrong_keys': meta['calls']}
    assert 'case-' not in json.dumps(data) and 'receipts' not in json.dumps(data)
    assert all(c.body[0] not in json.dumps(data, ensure_ascii=False) for c in pilot.CASES)
    broken = tmp_path / blocks[-1]
    stop = broken / 'stopped.json'
    stop.write_text('{}')
    with pytest.raises(ValueError, match='Stopped'):
        raw(tmp_path)
    stop.unlink()
    index = mod.indices(blocks[-1])[0]
    file = broken / f'case-{index}.json'
    record = one.read(file)
    record['records'].reverse()
    file.write_text(json.dumps(record, sort_keys=True))
    with pytest.raises(ValueError, match='receipt'):
        raw(tmp_path)
    header = one.read(broken / 'complete.json')
    header['receipts'][str(index)] = mod.prior.probe.fingerprint(record)
    (broken / 'complete.json').write_text(json.dumps(header))
    with pytest.raises(ValueError, match='order'):
        raw(tmp_path)
    file.unlink()
    with pytest.raises(FileNotFoundError):
        raw(tmp_path)


@pytest.mark.parametrize('mod', [pilot, binding, scope])
def test_device_stop_never_yields_a_result(mod, tmp_path, monkeypatch):
    def stop():
        raise RuntimeError('private diagnostic')
    monkeypatch.setattr(mod.checker, 'check', lambda *args: Outcome.LOCAL)
    with pytest.raises(RuntimeError, match='private diagnostic'):
        mod.run('A', 'stub', SimpleNamespace(tokenize=lambda *a, **kw: [1]),
                SimpleNamespace(peak=5000, sample=stop), tmp_path, mod.manifest())
    assert [f.name for f in tmp_path.iterdir()] == ['stopped.json']
    data = one.read(tmp_path / 'stopped.json')
    assert data['completed'] == 0 and 'private diagnostic' not in json.dumps(data)
