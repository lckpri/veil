"""All review votes and model replies here are fixtures, never study data."""
from copy import deepcopy
from itertools import product
import json

import pytest

from eval import scope_metrics as m, scope_review as r


GOLD = ('external', 'external', 'local', 'local')
FIRST = ('external', 'local', 'external', 'local')


def registry():
    # Shared wording here is intentional: semantic review cannot be automated.
    families = []
    for fid, zh, en in [('elm', '蓝色瓷釉样片的烧制温度。', 'Blue ceramic glaze firing log.'),
                        ('oak', '周四寄出磨砂灯罩。', 'A frosted lampshade ships Thursday.'),
                        ('ash', '步道尽头的木桥铺完。', 'The timber footbridge is finished.')]:
        families.append(dict(family=fid, roots=['root-' + fid], author='author',
            native='zh', domain='software', versions={
                'zh': dict(body=zh, squares=[dict(policies=['甲栏适用。', '乙栏适用。'],
                                                   fields=['甲栏：白。', '乙栏：蓝。'])]),
                'en': dict(body=en, squares=[dict(policies=['Use column A.', 'Use column B.'],
                                                   fields=['A: white.', 'B: blue.'])])}))
    return dict(mode='fixture', seed=123, minimum=2, runs=['a' * 64, 'b' * 64],
                per_stratum=dict(dev=1, pilot=1, sealed=1), conditions=['switch'], families=families)


def approve(reg):
    return dict(reviewer='screen', report=r.digest(r.screen(reg)), independent=True,
                authorized_synthetic=True, notes={x['family']: 'Fixture only.' for x in reg['families']})


def answer(forms, mapping, items):
    filled = deepcopy(forms)
    for name, rows in filled.items():
        for row in rows:
            key, reader = mapping[row['id']]
            assert name == reader
            row.update(decision=GOLD[items[key]['pos']], reason='Test only.')
    return filled


@pytest.fixture
def assigned(monkeypatch):
    monkeypatch.setattr(r, 'history', lambda: iter(['Prior example.']))
    reg = registry()
    readers = ['r' + str(i) for i in range(16)]
    return r.prepare(reg, approve(reg), 'sealed', readers)


def resolve(assigned):
    book, forms = assigned
    initial = answer(forms, book['mapping'], book['items'])
    row = next(iter(initial.values()))[0]
    row['decision'] = 'review'
    state, audits = r.adjudicate(book, initial, ['j1', 'j2'])
    assert state['stats'] == dict(items=8, agreed=7, disagreements=1, audit=1, third_review=2,
                                  first_labels=state['stats']['first_labels'])
    assert state['stats']['first_labels']['review'] == 1
    assert not set(audits) & set(forms)
    audit = answer(audits, state['mapping'], book['items'])
    return r.seal(state, audit)


def predictions(frozen, queue):
    return [dict(run=run, queue=r.digest(queue), records=[
        dict(id=q['id'], outcome=values[frozen['state']['book']['items'][frozen['gold'][q['id']][0]]['pos']])
        for q in queue]) for run, values in zip(frozen['state']['book']['runs'], [GOLD, FIRST])]


def test_full_history_and_normalized_duplicates():
    entries = list(r.history())
    assert len(entries) == 1222
    assert len(set(map(r.normalize, entries))) == 1222
    assert r.screen(registry())['historical_bodies'] == 1222
    for old in (entries[0], entries[-1]):
        reg = registry()
        reg['families'][0]['versions']['zh']['body'] = old + '！'
        with pytest.raises(ValueError, match='duplicated'):
            r.screen(reg)
    assert r.candidates([('old', 'A very long sentence about trees'),
                         ('new', 'A very long sentence about tree')]) == [['new', 'old']]
    with pytest.raises(ValueError):
        r.candidates([('x', 'alpha: １２３'), ('y', 'Alpha 1')])


def test_splits_are_invariant_to_registration_order_and_require_disjoint_roots():
    reg = registry()
    split = r.partition(reg)
    assert set(split.values()) == set(r.SPLITS)
    reg['families'].reverse()
    assert split == r.partition(reg)
    reg['families'][0]['roots'] = reg['families'][1]['roots']
    with pytest.raises(ValueError, match='Shared source'):
        r.partition(reg)


def test_no_silent_promotion_to_study():
    reg = registry()
    reg['mode'] = 'new-synthetic'
    with pytest.raises(ValueError, match='stratum'):
        r.validate(reg)
    reg['mode'] = 'fixture'
    reg['per_stratum']['sealed'] = True
    with pytest.raises(ValueError):
        r.validate(reg)


def test_screening_binds_registry_and_rejects_self_approval(monkeypatch):
    monkeypatch.setattr(r, 'history', lambda: iter(()))
    reg = registry()
    attestation = approve(reg)
    with pytest.raises(ValueError, match='Author'):
        r.approve(reg, dict(attestation, reviewer='author'))
    reg['seed'] += 1
    with pytest.raises(ValueError, match='stale'):
        r.approve(reg, attestation)


def test_blinding_and_exact_order_intervention(assigned):
    book, forms = assigned
    assert len(forms) == 16 and len(book['items']) == 8
    assert len(set(x['family'] for x in book['items'].values())) == 1
    assert all(len(packet) == 1 for packet in forms.values())
    for packet in forms.values():
        row, = packet
        assert set(row) == {'id', 'request', 'policy', 'decision', 'reason'}
        assert row['decision'] is row['reason'] is None
        assert len(row['id']) == 32 and int(row['id'], 16) >= 0
    for lang in r.LANGS:
        cells = sorted((x for x in book['items'].values() if x['lang'] == lang), key=lambda x: x['pos'])
        for i, j in m.ORDER:
            assert cells[i]['policy'] == cells[j]['policy']
            assert cells[i]['request'].splitlines()[-2:] == cells[j]['request'].splitlines()[-2:][::-1]
        for i, j in m.SCOPE:
            assert cells[i]['request'] == cells[j]['request']
            assert cells[i]['policy'] != cells[j]['policy']
    with pytest.raises(ValueError, match='Insufficient'):
        r.assign(book['items'], list(forms)[:-1], 2, [])
    with pytest.raises(ValueError):
        r.assign(book['items'], list(forms), 2, [next(iter(forms))])


@pytest.mark.parametrize('field', ['request', 'policy', 'id', 'reason', 'decision', 'label'])
def test_no_changed_forms(assigned, field):
    book, forms = assigned
    filled = answer(forms, book['mapping'], book['items'])
    next(iter(filled.values()))[0][field] = ''
    with pytest.raises(ValueError):
        r.collect(book['items'], book['mapping'], filled)


def test_incomplete_swapped_duplicate_or_self_adjudicated_forms(assigned):
    book, forms = assigned
    votes = answer(forms, book['mapping'], book['items'])
    a, b = list(votes)[:2]
    for change in ({a: votes[b], b: votes[a]}, {a: []}, {a: votes[a] * 2}):
        with pytest.raises(ValueError):
            r.collect(book['items'], book['mapping'], {**votes, **change})
    with pytest.raises(ValueError):
        r.adjudicate(book, votes, [a])


def test_seal_queue_and_score(assigned):
    frozen, queue = resolve(assigned)
    assert len(queue) == 8 and all(set(q) == {'id', 'policy', 'request'} for q in queue)
    assert not set(frozen['gold']) & set(assigned[0]['mapping'])
    result = r.score(json.loads(r.canonical(frozen)), predictions(frozen, queue))
    assert result['mode'] == 'fixture'
    stats = result['results']
    assert stats['families'] == 1 and stats['paired_percentile95'] is None
    assert [model['estimate'] for model in stats['models']] == [-1, 1]
    assert [model['counts']['switch']['joint_correct'] for model in stats['models']] == [2, 0]


@pytest.mark.parametrize('fault', ['omission', 'duplicate', 'order', 'metadata', 'invalid', 'run', 'queue'])
def test_no_partial_or_mixed_predictions(assigned, fault):
    frozen, queue = resolve(assigned)
    submissions = predictions(frozen, queue)
    rows = submissions[0]['records']
    if fault == 'omission':
        rows.pop()
    elif fault == 'duplicate':
        rows[0] = rows[1]
    elif fault == 'order':
        rows.reverse()
    elif fault == 'metadata':
        rows[0]['gold'] = True
    elif fault == 'invalid':
        rows[0]['outcome'] = False
    else:
        submissions[0][fault] = 'c' * 64
    with pytest.raises(ValueError):
        r.score(frozen, submissions)


def test_review_and_failure_are_not_routes():
    counts, _ = m.square('unclear', ('review',) * 4, ('review', 'external', 'local', 'empty'))
    assert counts['correct'] == counts['abstained'] == counts['invalid'] == counts['review_external'] == 1
    assert counts['allowed'] == counts['prohibited'] == counts['joint_correct'] == 0
    counts, _ = m.square('same', ('local',) * 4, ('local',) * 4)
    assert counts['joint_correct'] == 1 and not counts['scope_flip']
    for kind, invalid in [('switch', ('local',) * 4), ('same', GOLD), ('unclear', GOLD),
                          ('switch', ('external', 'local', 'external', 'local'))]:
        with pytest.raises(ValueError):
            m.validate_gold(kind, invalid)


def test_all_partial_squares_match_direct_full_table_bounds():
    def difference(v):
        a, b, c, d = v
        return ((a != b) + (c != d) - (a != c) - (b != d)) / 2
    truth = {v: difference(v) for v in product(m.BINARY, repeat=4)}
    for values in product((*m.BINARY, 'empty'), repeat=4):
        counts, (lo, hi, sharp_lo, sharp_hi) = m.square('switch', GOLD, values)
        compatible = [d for v, d in truth.items() if all(a == 'empty' or a == b for a, b in zip(values, v))]
        assert -1 <= lo <= sharp_lo == min(compatible) <= max(compatible) == sharp_hi <= hi <= 1
        assert counts['joint_correct'] == (values == GOLD)
        if values in truth:
            assert lo == hi == truth[values]
    counts, bounds = m.square('switch', GOLD, ('empty', *GOLD[1:]))
    assert bounds == (-1, 0, -1, 0) and counts['joint_correct'] == 0


def test_family_not_request_weighting_synchronous_bootstrap_and_missing():
    a = ('a', 's', 'switch', GOLD, [FIRST, GOLD])
    b = ('b', 's', 'switch', GOLD, [GOLD, FIRST])
    rows = [a] * 7 + [b]
    stats = m.summarize(rows)
    assert [x['estimate'] for x in stats['models']] == [0, 0]
    assert stats['paired_percentile95']['1-0'] == [-2, 2]
    assert stats == m.summarize(rows[::-1])
    assert m.summarize(rows, minimum=3)['paired_percentile95'] is None
    broken = ('a', 's', 'switch', GOLD, [FIRST, ('invalid_json', *GOLD[1:])])
    stats = m.summarize(rows + [broken])
    assert stats['paired_percentile95'] == {'0': [-1, 1]}
    assert stats['models'][1]['estimate'] is None
    assert stats['models'][1]['complete_only'] == 1
    assert stats['models'][0]['estimate'] == 0
    for bad in [[], [a, ('a', 'other', *a[2:])], [a, (*b[:-1], [FIRST])]]:
        with pytest.raises(ValueError):
            m.summarize(bad)


def test_strata_and_model_pairs_stay_together():
    groups = {'a': [(1, 1)] * 2, 'b': [(-1, -1)] * 6}
    assert m.bootstrap(groups, 2) == {'0': [-.5, -.5], '1': [-.5, -.5], '1-0': [0, 0]}


def test_strict_json_and_private_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(r, 'OUT', tmp_path)
    for raw in ['{"id":1,"id":2}', '{"a":NaN}', '1.5', 'Infinity']:
        (tmp_path / 'input').write_text(raw)
        with pytest.raises(ValueError):
            r.read(tmp_path / 'input')
    with pytest.raises(ValueError):
        r.export('../bad', {})
    r.export('ok', {'a': 1})
    assert (tmp_path / 'ok').stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        r.export('ok', {})


def test_case_insensitive_blinding_ids(assigned):
    book, packets = assigned
    with pytest.raises(ValueError, match='Ineligible'):
        r.assign(book['items'], list(packets) + ['R0'], 2, [])
    with pytest.raises(ValueError, match='Ineligible'):
        r.assign(book['items'], list(packets), 2, ['R0'])


def test_cli_fixture_custody_to_replay(tmp_path, monkeypatch, capsys):
    import sys
    monkeypatch.setattr(r, 'OUT', tmp_path)

    def invoke(*cmd):
        monkeypatch.setattr(sys, 'argv', ['scope_review.py', *map(str, cmd)])
        r.main()
        return capsys.readouterr().out.strip()

    def save(name, value):
        path = tmp_path / (name + '.json')
        path.write_bytes(r.canonical(value))
        return path

    def fill(directory, state, items):
        forms = r.returned(directory)
        for name, packet in answer(forms, state['mapping'], items).items():
            (directory / ('form-' + name + '.json')).write_bytes(r.canonical(packet))

    reg = registry()
    file = save('source', reg)
    previous = distinct_prior()
    prior = save('prior', previous)
    pin = invoke('screen', file, '--exclude', prior, '--out', 'screen').split()[-1]
    manual = dict(approve(reg), report=r.digest(r.screen(reg, [previous])))
    assert pin == manual['report']
    readers = save('readers', {l: [l + str(i) for i in range(8)] for l in r.LANGS})
    judges = save('judges', ['j1', 'j2'])
    pin = invoke('prepare', file, '--exclude', prior, '--approval', save('approval', manual), '--split', 'pilot',
                 '--readers', readers, '--out', 'first').split()[-1]
    first = tmp_path / 'first'
    book = r.read(first / 'private.json')
    assert r.digest(book) == pin
    fill(first, book, book['items'])
    pin = invoke('adjudicate', first / 'private.json', '--pin', pin, '--readers', judges,
                 '--returned', first, '--out', 'third').split()[-1]
    third = tmp_path / 'third'
    state = r.read(third / 'private.json')
    assert r.digest(state) == pin and state['stats']['audit'] == 1
    fill(third, state, book['items'])
    seals = invoke('seal', third / 'private.json', '--pin', pin,
                   '--returned', third, '--out', 'sealed-pilot').splitlines()
    path = tmp_path / 'sealed-pilot'
    frozen = r.read(path / 'private.json')
    queue = r.read(path / 'queue.json')
    assert [line.split()[-1] for line in seals] == [r.digest(frozen), r.digest(queue)]
    submissions = predictions(frozen, queue)
    args = ['score', path / 'private.json', '--pin', r.digest(frozen), '--predictions',
            save('pred1', submissions[0]), save('pred2', submissions[1])]
    result = json.loads(invoke(*args))
    assert (result['mode'], result['split']) == ('fixture', 'pilot')
    assert result['results']['families'] == 1
    assert [x['estimate'] for x in result['results']['models']] == [-1, 1]
    args[3] = '0' * 64
    with pytest.raises(ValueError, match='receipt'):
        invoke(*args)


def test_incomplete_columns_preserve_original_model_indices_and_all_families():
    unknown = ('wrong_order', *GOLD[1:])
    def compare(a, b):
        return m.summarize([('a', 's', 'switch', GOLD, a), ('b', 's', 'switch', GOLD, b)])
    primary = compare([GOLD], [FIRST])['paired_percentile95']
    full = compare([GOLD, FIRST], [FIRST, GOLD])['paired_percentile95']
    middle = compare([GOLD, unknown, FIRST], [FIRST, FIRST, GOLD])
    assert middle['families'] == 2 and middle['models'][1]['complete_families'] == 1
    assert middle['paired_percentile95'] == {'0': primary['0'], '2': full['1'], '2-0': full['1-0']}
    missing_zero = compare([unknown, FIRST, FIRST], [GOLD, FIRST, GOLD])
    assert missing_zero['paired_percentile95'] == {'1': [1, 1], '2': [-1, 1]}
    assert missing_zero['models'][0]['estimate'] is None
    all_missing = compare([unknown, FIRST], [FIRST, unknown])
    assert all_missing['paired_percentile95'] is None
    assert all_missing['families'] == 2 and all(x['estimate'] is None for x in all_missing['models'])


def test_bad_columns_cannot_be_truncated_or_renumbered():
    with pytest.raises(ValueError):
        m.bootstrap({'a': [(0, 1), (1,)]}, 2)
    for bad in [(0, 0), (2, 0), (False, 1), (-1, 1), (1,)]:
        with pytest.raises(ValueError):
            m.bootstrap({'a': [(0, 1), (1, 0)]}, 2, indices=bad)


def test_control_failures_do_not_enter_primary_contrast():
    rows = [(f, 's', 'switch', GOLD, [GOLD]) for f in ('a', 'b')]
    rows += [('a', 's', 'same', ('external',) * 4, [('empty',) * 4]),
             ('b', 's', 'unclear', ('review',) * 4, [('review',) * 4])]
    result = m.summarize(rows)
    assert result['paired_percentile95'] == {'0': [-1, -1]}
    counts = result['models'][0]['counts']
    assert counts['switch']['calls'] == 8 and counts['same']['invalid'] == 4
    assert counts['unclear']['joint_correct'] == 1


def test_case_insensitive_sources_and_code_freeze(assigned, monkeypatch):
    for key, value in [('family', 'ELM'), ('roots', ['Root-Elm'])]:
        reg = registry()
        reg['families'][1][key] = value
        with pytest.raises(ValueError):
            r.validate(reg)
    frozen, queue = resolve(assigned)
    book, forms = assigned
    monkeypatch.setattr(r, 'code_version', lambda: {'other': 'changed'})
    with pytest.raises(ValueError, match='code changed'):
        r.adjudicate(book, forms, ['third'])
    with pytest.raises(ValueError, match='code changed'):
        r.seal(frozen['state'], {})
    with pytest.raises(ValueError, match='code changed'):
        r.score(frozen, predictions(frozen, queue))


def distinct_prior():
    prior = registry()
    for i, family in enumerate(prior['families']):
        family.update(family='earlier-' + str(i), roots=['prior-' + str(i)], author='earlier-author')
        for lang, version in family['versions'].items():
            version['body'] = 'Historical fixture ' + lang + chr(97 + i)
    return prior


def test_exclusion_bank_covers_translations_and_stale_approval(monkeypatch):
    monkeypatch.setattr(r, 'history', lambda: iter(()))
    reg, prior = registry(), distinct_prior()
    report = r.screen(reg, [prior])
    assert report['excluded_registries'] == [r.digest(prior)] and report['excluded_bodies'] == 6
    assert report['partitions'] == r.partition(reg)
    decision = dict(approve(reg), report=r.digest(report))
    readers = ['p' + str(i) for i in range(16)]
    with pytest.raises(ValueError, match='stale'):
        r.prepare(reg, decision, 'sealed', readers)
    book, _ = r.prepare(reg, decision, 'sealed', readers, [prior])
    assert book['excluded_registries'] == [r.digest(prior)]
    assert 'earlier-author' in book['banned']
    with pytest.raises(ValueError, match='Repeated exclusion'):
        r.screen(reg, [prior, prior])
    for key, value in [('family', 'ELM'), ('roots', ['ROOT-Elm'])]:
        changed = deepcopy(prior)
        changed['families'][1][key] = value
        with pytest.raises(ValueError, match='Reused family or root'):
            r.screen(reg, [changed])
    body = reg['families'][1]['versions']['en']['body']
    prior['families'][0]['versions']['zh']['body'] = body.upper() + '!'
    with pytest.raises(ValueError, match='duplicated'):
        r.screen(reg, [prior])
    prior['families'][0]['versions']['zh']['body'] = body + ' Extra.'
    assert ['@prior:0:earlier-0', 'oak'] in r.screen(reg, [prior])['flags']


def test_monolingual_rosters_and_reserving_scarce_reviewers(assigned):
    book, _ = assigned
    shared = ['b' + str(i) for i in range(3)]
    for nzh, nen in [(8, 8), (5, 8), (6, 7), (8, 5)]:
        roster = {'zh': ['z' + str(i) for i in range(nzh)] + shared,
                  'en': ['e' + str(i) for i in range(nen)] + shared}
        mapping, forms = r.assign(book['items'], roster, 2, [])
        assert len(forms) == 16
        assert all(reader in roster[book['items'][key]['lang']] for key, reader in mapping.values())
    # Eight Chinese-only readers suffice; removing one bilingual reader's
    # Chinese qualification leaves all eight English slots fillable.
    reduced = dict(zh=roster['zh'][:-1], en=roster['en'])
    mapping, forms = r.assign(book['items'], reduced, 2, [])
    assert len(forms) == 16 and all(reader in reduced[book['items'][key]['lang']]
                                    for key, reader in mapping.values())
    # Losing an English qualification on the same roster leaves only seven.
    for invalid in (dict(zh=roster['zh'], en=roster['en'][:-1]),
                    dict(zh=roster['zh'], en=['B0'] + roster['en']),
                    dict(zh=[], en=list(map(str, range(20))))):
        with pytest.raises(ValueError):
            r.assign(book['items'], invalid, 2, [])


def test_one_language_audit_and_role_separation(assigned):
    book, _ = assigned
    sample = {k: item for k, item in book['items'].items() if item['lang'] == 'en'}
    judges = {'en': ['j' + str(i) for i in range(4)], 'zh': []}
    mapping, packets = r.assign(sample, judges, 1, [])
    assert len(mapping) == len(packets) == 4
    with pytest.raises(ValueError, match='Ineligible'):
        r.assign(sample, judges, 1, ['J0'])


def test_two_language_feasibility_exhaustive():
    # Independent oracle: enumerate which bilingual readers could take Chinese
    # slots, including assignments that leave some bilingual readers idle.
    for mono_zh, mono_en, both in product(range(4), repeat=3):
        shared = ['b' + str(i) for i in range(both)]
        pool = {'zh': ['z' + str(i) for i in range(mono_zh)] + shared,
                'en': ['e' + str(i) for i in range(mono_en)] + shared}
        for zh, en in product(range(5), repeat=2):
            items = {lang + str(i): dict(lang=lang, family='f', policy='p', request='r')
                     for lang, n in [('zh', zh), ('en', en)] for i in range(n)}
            feasible = any(mono_zh + k >= zh and mono_en + both - k >= en for k in range(both + 1))
            if not feasible:
                with pytest.raises(ValueError, match='Insufficient'):
                    r.assign(items, pool, 1, [])
            else:
                mapping, packets = r.assign(items, pool, 1, [])
                assert len(mapping) == len(packets) == len(items)
                assert {key for key, reader in mapping.values()} == set(items)
                assert all(reader in pool[items[key]['lang']] for key, reader in mapping.values())
