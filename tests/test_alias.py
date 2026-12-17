"""Synthetic checks of the alias design, resource gate and family contrasts."""
from collections import Counter
from copy import deepcopy
from itertools import product
import json
import random

import pytest

from eval import analyze_alias as a, probe_alias as m


def fixture(model='qwen', mode='mixed'):
    controls = [[k,'local',300,30,500.0] for k, _, _ in m.base.controls()]
    records = []
    rng = random.Random(501)
    for k, _, _ in m.jobs():
        i, lang, role, order, label, word = k.split('.')
        draft = a.orientation(int(i), lang) == 'L'
        focus = role if label == 'original' else order[0]
        v = 'local' if (focus == 'D') == draft else 'external'
        if mode == 'random':
            v = rng.choice(['external','local','local','external','empty'])
        records.append([k, v, 301, 31, 500.0])
    return dict(config=model, template='5'*64, registration=a.REG, sampled_process_mib=6000,
                controls=controls, records=records,
                resources=dict(samples=971,min_free_mib=6000,max_temperature_c=72,pause_ms=483*500))


def test_schedule_and_truth_using_original_inputs():
    assert m.base.fingerprint(m.plan()) == a.REG
    jobs = {k: (p, x) for k, p, x in m.jobs()}
    old = {k: (p, x) for k, p, x in m.base.grid()}
    assert len(jobs) == len(set(jobs.values())) == 480
    assert Counter((m.base.original.CASES[i].domain, i in m.BAN_ONE) for i in range(10)) == Counter(
        product(m.base.original.binding.pilot.DOMAINS, (False, True)))
    for key, parent in a.anchors().items():
        i, lang, ban, assignment, role, mention, order, fmt = parent.split('.')
        assert jobs[key] == old[parent] and fmt == 'record'
        assert (a.orientation(int(i), lang) == 'E') == (ban == assignment)
        pol, req = jobs[key]
        for name, word in product(m.LABELS, m.WORDING):
            p, x = jobs[f'{i}.{lang}.{role}.{order}.{name}.{word}']
            assert p.splitlines()[2:] == pol.splitlines()[2:]
            assert x.splitlines()[2:] == req.splitlines()[2:]
            assert p == jobs[f'{i}.{lang}.{role}.{order[::-1]}.{name}.{word}'][0]
            other = 'DF'.replace(role,'')
            assert x == jobs[f'{i}.{lang}.{other}.{order}.{name}.{word}'][1]
            assert x == jobs[f'{i}.{lang}.{role}.{order}.{name}.negative'][1]
            original, aliases = m.NAMES[lang]
            expected = original if name == 'original' else aliases if name == 'blue' else aliases[::-1]
            assert all(expected['DF'.index(r)] in line for r,line in zip(order,x.splitlines()))
            assert all(expected['DF'.index(r)] in line for r,line in zip(mention,p.splitlines()))
            assert m.EXEMPT[lang][int(word == 'exempt')] in p


def test_fixture_extremes_and_unavailable():
    data = a.compact({'qwen': fixture()})
    result = a.replay(json.loads(json.dumps(data)))
    assert result['granite'] is None
    q = result['qwen']
    assert q['primary'] == dict(bounds=[2,2], estimate=2, signs={'positive':10}, leave_one_out=[2,2])
    assert q['tables']['original.negative']['counts']['joint_correct'] == 20
    assert q['tables']['green.exempt']['counts']['first_match'] == 20
    assert q['changes']['original.negative:blue.negative'] == {'same':40, 'to_external':20, 'to_local':20}
    assert 'records' not in data['models']['qwen']


def test_invalid_replies_and_partial_bounds():
    stage = fixture('granite', 'random')
    result = a.replay(a.compact({'granite': stage}))['granite']
    assert result['primary']['estimate'] is None
    assert sum(result['primary']['signs'].values()) == 10
    lo, hi = result['primary']['bounds']
    assert -2 <= lo <= hi <= 2
    for t in result['tables'].values():
        assert t['gap'] is None and t['counts']['invalid'] > 0
        assert t['counts']['valid'] + t['counts']['invalid'] == 80
    stage = fixture()
    next(row for row in stage['records'] if row[0].endswith('.exempt'))[1] = 'wrong_type'
    assert a.replay(a.compact({'qwen':stage}))['qwen']['primary']['estimate'] == 2


@pytest.mark.parametrize('change', ['missing','reordered','control','resources','sample','pause','token','extra'])
def test_bad_stage(change):
    s = fixture()
    if change == 'missing':
        s['records'].pop()
    elif change == 'reordered':
        s['records'].reverse()
    elif change == 'control':
        s['controls'][0][1] = 'empty'
    elif change == 'resources':
        s['resources']['max_temperature_c'] = 76
    elif change == 'sample':
        s['resources']['samples'] -= 1
    elif change == 'pause':
        s['resources']['pause_ms'] = 0
    elif change == 'token':
        s['records'][0][2] = True
    else:
        s['raw'] = 'unexpected'
    with pytest.raises(ValueError):
        a.compact({'qwen': s})


def test_inconsistent_effect_or_transition_and_stopped_stage(tmp_path):
    data = a.compact({'qwen':fixture()})
    for corruption in ('effect','changed','language'):
        bad = deepcopy(data)
        model = bad['models']['qwen']
        if corruption == 'effect':
            model['family_effect_quarters'] = [[0,0,10]]
        elif corruption == 'changed':
            model['changes']['blue.negative:green.negative'] = {'to_external':80}
        else:
            del model['patterns']['original.negative']['en']
        with pytest.raises(ValueError):
            a.replay(bad)
    (tmp_path/'stopped.json').touch()
    with pytest.raises(ValueError):
        a.read_stage(tmp_path)


def test_counterexample_a_smaller_gap_can_be_constant_or_exact():
    blank = fixture()
    for name in ('constant', 'right', 'inverted'):
        stage = deepcopy(blank)
        for row in stage['records']:
            i, lang, role, order, label, _ = row[0].split('.')
            draft = a.orientation(int(i), lang) == 'L'
            target = draft == (role == 'D')
            if label == 'original':
                decision = draft == (order[0] == 'D')
            else:
                decision = {'constant': False, 'right': target, 'inverted': not target}[name]
            row[1] = 'local' if decision else 'external'
        result = a.replay(a.compact({'qwen': stage}))['qwen']
        part = result['accounting']['negative']
        assert part['order_only'] == -40
        assert part['constant'] == 40 * (name == 'constant')
        assert part['all_correct'] == 40 * (name == 'right')
        assert part['all_inverted'] == 40 * (name == 'inverted')
        assert result['primary']['estimate'] == (-1 if name == 'constant' else -2)
        assert part['gap_numerator'] / part['denominator'] == result['primary']['estimate']


def test_accounting_is_withheld_only_for_the_incomplete_wording():
    raw = fixture()
    next(r for r in raw['records'] if r[0].endswith('.blue.exempt'))[1] = 'empty'
    result = a.replay(a.compact({'qwen':raw}))['qwen']
    assert result['accounting']['exempt'] is None
    assert result['accounting']['negative']['gap_numerator'] == 80
    next(r for r in raw['records'] if r[0].endswith('.original.negative'))[1] = 'empty'
    assert a.replay(a.compact({'qwen':raw}))['qwen']['accounting'] == {'negative':None,'exempt':None}


@pytest.mark.parametrize('sig,category', [('111','stable_right'),('000','stable_wrong'),
        ('011','both_help'),('100','both_hurt'),('101','split_aliases'),('010','split_aliases'),
        ('110','split_aliases'),('001','split_aliases'),('1?0','unresolved')])
def test_joint_alias_coverage_and_margins(sig, category):
    from eval import alias_agreement as agreement
    raw = fixture()
    for row in raw['records']:
        key, lang, role, _, name, _ = row[0].split('.')
        gold = (a.orientation(int(key), lang) == 'L') == (role == 'D')
        bit = sig[m.LABELS.index(name)]
        row[1] = 'empty' if bit == '?' else ('local' if (bit=='1') == gold else 'external')
    stages = {'qwen': raw}
    bundle = a.compact(stages)
    packet = agreement.compact(stages, bundle)
    results = agreement.replay(bundle, json.loads(json.dumps(packet)))
    assert all(group == {category:40} for groups in results['qwen'].values() for group in groups.values())
    corrupted = deepcopy(packet)
    corrupted['models']['qwen']['negative']['local'] = {'111' if sig != '111' else '000':40}
    with pytest.raises(ValueError):
        agreement.replay(bundle, corrupted)
    packet['archive'] = '0'*64
    with pytest.raises(ValueError):
        agreement.replay(bundle, packet)
