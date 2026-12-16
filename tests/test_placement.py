"""Template, instrumentation and paired-inference checks. No model or GPU."""
import json
from collections import Counter
from types import SimpleNamespace

import pytest
import yaml

from eval import analyze_placement as analysis
from eval import probe_placement as probe


@pytest.mark.parametrize('lang,task,short', [
    ('en', 'Extract as JSON: name, city.', 'Extract: name, city.'),
    ('cn', '请提取姓名、地点,以JSON返回,键名为 name、city。', '请提取姓名、地点,键名为 name、city。'),
    ('cn', '请提取以下字段并以 JSON 返回：姓名、地点。', '请提取以下字段：姓名、地点。'),
    ('cn', '提取以下字段并以JSON输出:姓名、地点。', '提取以下字段:姓名、地点。'),
])
def test_only_template_clause_and_sentence_are_changed(lang, task, short):
    fmt, control = probe.SENTENCES[lang]
    body = 'Synthetic [PERSON_1]. JSON is part of the document.'
    framed = '\n\n---\n' + body + '\n---'
    full = task + framed + '\n\n' + fmt
    item = probe.prior.probe.Input(full, body, 'policy')
    views = probe.variants(item, lang, probe.prior.variants(item))
    assert set(views) == set(probe.CELLS)
    for flag, prefix in [('0', short), ('1', task)]:
        assert views[flag + '--'] == prefix + framed
        for kind, sentence in [('J', fmt), ('C', control)]:
            assert views[flag + 'P' + kind] == prefix + '\n\n' + sentence + framed
            assert views[flag + 'S' + kind] == prefix + framed + '\n\n' + sentence
    assert views['1SJ'] == full


@pytest.mark.parametrize('bad_task', ['Extract: name.', 'A as JSON: B as JSON: name.', 'JSON as JSON: name.'])
def test_never_guess_an_unrecognized_or_ambiguous_boundary(bad_task):
    full = bad_task + '\n\n---\nBody\n---\n\n' + probe.SENTENCES['en'][0]
    item = probe.prior.probe.Input(full, 'Body', 'policy')
    with pytest.raises(ValueError, match='inline'):
        probe.variants(item, 'en', probe.prior.variants(item))


@pytest.mark.parametrize('remaining,documents', [(False, 40), (True, 59)])
def test_design_preserves_anchors_and_counterbalances_each_complete_block(remaining, documents):
    meta, cases, items, views, orders = probe.design(remaining)
    assert len(cases) == documents and meta['calls'] == 12 * documents
    assert len(probe.KEYS) == len(set(probe.KEYS)) == 12
    for i, (item, variants, order) in enumerate(zip(items, views, orders)):
        assert variants['1SJ'] == item.full
        assert variants['1--'] == probe.prior.variants(item)['110']
        assert all(v.count(item.body) == 1 for v in variants.values())
        assert sorted(order) == sorted(probe.KEYS)
        assert order == probe.schedule(meta['cohort'], i)
        for k in probe.REPEATS:
            assert abs(order.index(k) - order.index(k[:-1])) >= 3
    for start in range(0, documents, 12):
        block = orders[start:start + 12]
        for slot in zip(*block):
            assert len(set(slot)) == len(block)


@pytest.mark.parametrize('remaining', [False, True])
def test_gateway_remasking_reproduces_checker_calls(remaining, monkeypatch):
    """Compare at the model boundary, not just the final visible user message."""
    bench, llm = probe.prior.bench, probe.prior.llm
    types = yaml.safe_load((probe.ROOT / 'policy.yaml').read_text(encoding='utf-8'))['mask_types']
    policies = yaml.safe_load((probe.ROOT / 'eval/domains.yaml').read_text(encoding='utf-8'))
    monkeypatch.delenv('VEIL_LLM_CACHE', raising=False)
    monkeypatch.setattr(llm, '_CLS_CACHE', llm._LRU())
    monkeypatch.setattr(llm, '_load', lambda *args, **kwargs: pytest.fail('model touched'))
    calls = []

    def capture(path, system, user, max_tokens, schema=None, temperature=0.0, think=False):
        # Do not sort: the field order is part of the decoding contract.
        calls.append((system, user, max_tokens, json.dumps(schema), temperature, think))
        return '{"violates":false,"category":"","reason":""}'

    monkeypatch.setattr(llm, '_chat', capture)
    _, cases, items, views, _ = probe.design(remaining)
    for case, item, fixed in zip(cases, items, views):
        request = bench.build_request(case, 'offline')
        raw = probe.prior.probe.Input(request['messages'][0]['content'], case['text'], item.policy)
        variants = probe.variants(raw, case['lang'], probe.prior.variants(raw))
        pipe = bench.Pipeline(bench.Policy(mask_types=types, dictionary=case['crm'], local_ner=False,
                              local_model_path='stub', sensitive_method='fast',
                              sensitive_content=policies[case['domain']]['policy']))
        for key, text in variants.items():
            calls.clear()
            request['messages'][0]['content'] = text
            _, _, decision = pipe.prepare(request, bench.OpenAIFormat)
            assert decision.action == 'api' and decision.content_check is not None
            expected = probe.prior.probe.Input(fixed[key], item.body, item.policy)
            probe.prior.probe.classify('stub', expected, 'full_decision')
            assert len(calls) == 2 and calls[0] == calls[1]


def test_length_check_uses_full_user_message_and_rejects_token_mismatch():
    views = probe.design()[3][:1]
    seen = []

    def tokenize(data, *, add_bos, special):
        assert add_bos is False and special is True
        assert data.startswith(b'<<<\n') and data.endswith(b'\n>>>\n/no_think')
        seen.append(data)
        return list(data.decode())

    result = probe.check_lengths(views, tokenize)
    assert result['matched_sets'] == 2 and len(seen) == 8
    assert len(result['token_counts_sha256']) == 64
    with pytest.raises(ValueError, match='Length mismatch'):
        probe.check_lengths(views, lambda data, **kwargs: [1] * (1 + int(data == seen[0])))


def test_failure_after_one_document_counts_twelve_not_ten(tmp_path, monkeypatch):
    plan = probe.design()
    calls = []

    def classify(path, item, condition):
        assert condition == 'full_decision'
        if len(calls) == 12:
            raise RuntimeError('private message')
        calls.append(item.full)
        return False, .1

    monkeypatch.setattr(probe.prior.probe, 'classify', classify)
    with pytest.raises(RuntimeError, match='private message'):
        probe.run(plan, 'stub', SimpleNamespace(peak=1, sample=lambda: None), tmp_path, {})
    assert Counter(calls)[plan[3][0]['1SJ']] == Counter(calls)[plan[3][0]['1SC']] == 2
    stopped = analysis.read(tmp_path / 'stopped.json')
    assert stopped['position'] == 1 and stopped['completed_calls'] == 12
    assert 'private message' not in json.dumps(stopped)
    assert not (tmp_path / 'complete.json').exists()


def test_error_direction_discordances_and_repeat_sensitivity():
    def pattern(*wrong):
        # For prohibited documents a zero bit (external) is an error.
        return ''.join('0' if k in wrong else '1' for k in probe.KEYS)

    hist = {pattern('1SJ'): 7, pattern('1SC'): 1, pattern('1SJ', '1SC'): 2}
    rows = analysis.error_rows(hist, True, 10)
    result = analysis.summarize([rows], draws=300)
    effects = result['effects']
    assert result['errors']['1SJ'] == 9 and result['errors']['1SC'] == 3
    assert effects['main']['errors_added'] == 7 and effects['main']['errors_removed'] == 1
    assert effects['main']['mcnemar_exact_p'] == 18 / 256
    assert effects['main']['pp'] == effects['position_interaction']['pp'] == 60
    assert effects['inline_interaction']['pp'] == 60
    assert effects['json_vs_none']['pp'] - effects['control_vs_none']['pp'] == 60
    assert effects['replicate']['pp'] == 0 and effects['both_measures_mean']['pp'] == 30
    assert effects['repeat_json']['disagree'] == 9 and effects['repeat_control']['disagree'] == 3
    allowed = analysis.summarize([analysis.error_rows(hist, False, 10)], draws=300)
    assert allowed['effects']['main']['pp'] == -60
    assert allowed['effects']['main']['errors_added'] == 1
    assert allowed['effects']['main']['errors_removed'] == 7


def test_stability_is_not_correctness_and_excludes_repeats():
    hist = {'1' * 10 + '00': 4, '0' * 10 + '11': 3, '10' * 6: 2}
    for truth, correct, wrong in [(True, 4, 3), (False, 3, 4)]:
        rows = analysis.error_rows(hist, truth, 9)
        result = analysis.summarize([rows], draws=5)
        assert result['ten_settings'] == dict(all_correct=correct, all_wrong=wrong, variable=2)
        assert result['effects']['repeat_json']['disagree'] == 7


def test_repeat_profile_is_exhaustive_and_does_not_double_count_flips():
    # Final four columns: J, C, J repeat, C repeat. For allowed rows, 1 is an error.
    hist = {'0' * 8 + bits: i for i, bits in enumerate(
        ('0000', '1111', '1010', '0101', '1001', '1110', '0010'), start=1)}
    for truth, expected in [(False, (1, 2, 3, 4)), (True, (2, 1, 4, 3))]:
        rows = analysis.error_rows(hist, truth, 28)
        profile = analysis.summarize([rows], draws=5)['repeat_profile']
        correct, wrong, added, removed = expected
        assert profile == dict(both_correct=correct, both_wrong=wrong,
                               persistent_added=added, persistent_removed=removed,
                               any_repeat_disagreement=18)
        assert sum(profile.values()) == len(rows)


def test_observed_cohort_weights_preserved_in_every_draw():
    def rows(n, wrong):
        return [{k: k == wrong for k in probe.KEYS}] * n

    a, b = rows(2, '1SJ'), rows(6, '1SC')
    result = analysis.summarize([a, b], draws=200)
    assert result['cohort_sizes'] == [2, 6]
    assert result['effects']['main']['pp'] == -50
    assert result['effects']['main']['ci95_pp'] == [-50, -50]
    assert analysis.summarize([a, b], draws=200) == result
    assert analysis.summarize([rows(2, '0--')], draws=5)['effects']['main']['mcnemar_exact_p'] == 1
    with pytest.raises(ValueError):
        analysis.summarize([a, []])


def test_corrupt_counts_fail_before_resampling():
    for bad in ({'0' * 11: 2}, {'0' * 12: True}, {'0' * 12: 3}, {'1' * 11 + 'x': 2}, {'0' * 12: 2.0}):
        with pytest.raises(ValueError):
            analysis.error_rows(bad, True, 2)
    with pytest.raises(ValueError, match='registration'):
        analysis.designs({'files': {}})


def test_block_roundtrip_drops_positions_times_and_free_text(tmp_path, monkeypatch):
    plan = probe.design()
    meta, cases, items, _, orders = plan
    checks = {'matched_sets': 80, 'token_counts_sha256': 'b' * 64}
    manifest = dict(length_checks={'initial-4B': checks}, weights=probe.prior.WEIGHTS, runtime='0.3.19')
    model = dict(size='4B', weight_sha256=manifest['weights']['4B'], llama_cpp_python='0.3.19', **checks)
    monkeypatch.setattr(probe.prior.probe, 'classify', lambda *a: (True, .5))
    probe.run(plan, 'stub', SimpleNamespace(peak=1, sample=lambda: None), tmp_path, model)
    path = tmp_path / 'complete.json'
    data = analysis.read(path)
    data['private_note'] = 'unreviewed text'
    validate = lambda x: analysis.compact_block(x, (meta, cases, orders), '4B', manifest)
    assert validate(data) == {k: {'1' * 12: 20} for k in analysis.GROUPS}
    assert items[0].body not in json.dumps(data)
    for corrupt in (lambda d: d.update(order_verified=479), lambda d: d.update(errors=1),
                    lambda d: d.update(matched_sets=79), lambda d: d.update(token_counts_sha256='wrong'),
                    lambda d: d.update(weight_sha256='wrong'), lambda d: d['records'].pop(),
                    lambda d: d['records'][0]['order'].reverse(), lambda d: d['records'].reverse(),
                    lambda d: d['records'][1]['local'].pop('1SCr'),
                    lambda d: d['records'][0]['local'].update({'1SJ': 1}),
                    lambda d: d['records'][0]['seconds'].update({'0--': float('inf')})):
        invalid = analysis.read(path)
        corrupt(invalid)
        with pytest.raises(ValueError):
            validate(invalid)


@pytest.fixture
def four_blocks(tmp_path, monkeypatch):
    """Exercise the whole runner and export on simulated decisions, not GPU scores."""
    plans = [probe.design(remaining) for remaining in (False, True)]
    jobs = [[i, size] for i in (0, 1) for size in ('4B', '8B')]
    checks = {}
    monkeypatch.setattr(probe.prior.llm, '_load', lambda *a, **kw: pytest.fail('model touched'))
    device = SimpleNamespace(peak=1, sample=lambda: None)
    for i, size in jobs:
        plan = plans[i]
        tag = plan[0]['cohort'] + '-' + size
        checks[tag] = dict(matched_sets=2 * len(plan[1]), token_counts_sha256='c' * 64)
        model = dict(size=size, weight_sha256=probe.prior.WEIGHTS[size],
                     llama_cpp_python='0.0.0', **checks[tag])
        folder = tmp_path / tag
        folder.mkdir()
        # Opposite predictions between models and cohorts reveal a swapped block.
        local = (size == '4B') != bool(i)
        monkeypatch.setattr(probe.prior.probe, 'classify', lambda *a, answer=local: (answer, .01))
        probe.run(plan, 'stub', device, folder, model)
    manifest = dict(jobs=jobs, designs=[plan[0] for plan in plans], weights=probe.prior.WEIGHTS,
                    runtime='0.0.0', length_checks=checks,
                    files={'docs/results/placement_plan.md': plans[0][0]['plan_sha256']})
    monkeypatch.setattr(analysis, 'REGISTRATION', probe.prior.probe.fingerprint(manifest))
    return manifest


def test_cpu_cli_matches_raw_and_replay(four_blocks, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(analysis, 'DRAWS', 20)
    registration, export = tmp_path / 'manifest.json', tmp_path / 'review.json'
    registration.write_text(json.dumps(four_blocks))
    raw_args = ['analyze_placement.py', '--raw', str(tmp_path), '--manifest', str(registration),
                '--export-counts', str(export)]
    monkeypatch.setattr(analysis.sys, 'argv', raw_args)
    analysis.main()
    raw = json.loads(capsys.readouterr().out)
    assert raw['calls'] == 2376 and raw['draws'] == 20
    assert set(analysis.read(export)) == {'manifest', 'counts'}
    for size, missed, kept in [('4B', 20, 20), ('8B', 20, 39)]:
        groups = raw['models'][size]
        for key, n, errors in [('prohibited_external', 40, missed), ('allowed_local', 59, kept)]:
            result = groups[key]['pooled']
            assert result['documents'] == n
            assert result['errors'] == dict.fromkeys(probe.KEYS, errors)
    with pytest.raises(FileExistsError):
        analysis.main()
    monkeypatch.setattr(analysis.sys, 'argv', ['analyze_placement.py', '--replay', str(export)])
    analysis.main()
    assert json.loads(capsys.readouterr().out) == raw


def test_refuse_stops_incomplete_blocks_and_mixed_runs(four_blocks, tmp_path):
    last = tmp_path / 'remaining-8B' / 'complete.json'
    stop = last.with_name('stopped.json')
    stop.write_text('{}')
    with pytest.raises(ValueError, match='Stopped block'):
        analysis.compact(tmp_path, four_blocks)
    stop.unlink()
    data = analysis.read(last)
    for key, value in [('llama_cpp_python', '0.0.1'), ('cohort', 'initial'), ('size', '4B'),
                       ('errors', False), ('order_verified', 708.0), ('plan_sha256', 'changed')]:
        last.write_text(json.dumps(dict(data, **{key: value})))
        with pytest.raises(ValueError, match=key):
            analysis.compact(tmp_path, four_blocks)
    last.unlink()
    with pytest.raises(ValueError, match='Missing complete block'):
        analysis.compact(tmp_path, four_blocks)


def test_validate_entire_bundle_and_source_snapshot(four_blocks, tmp_path, monkeypatch):
    bundle = analysis.compact(tmp_path, four_blocks)
    counts = bundle['counts']
    for bad in ({'manifest': dict(four_blocks, runtime='0.0.1'), 'counts': counts},
                dict(bundle, counts={k: v for k, v in counts.items() if k != 'remaining-4B'}),
                dict(bundle, counts={**counts, 'remaining-8B': counts['initial-8B']}),
                dict(bundle, counts={**counts, 'initial-4B': {'allowed_local': {}}}),
                dict(bundle, note='unreviewed')):
        with pytest.raises(ValueError):
            analysis.analyze(bad, draws=2)
    monkeypatch.setattr(analysis, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='Frozen file changed'):
        analysis.analyze(bundle, draws=2)


def test_recorded_stop_keeps_only_complete_blocks(monkeypatch):
    monkeypatch.setattr(probe.prior.llm, '_load', lambda *a, **kw: pytest.fail('model touched'))
    archive = analysis.read(probe.ROOT / 'docs/results/placement_counts.json')
    report = analysis.analyze(archive)
    assert report['status'] == 'interrupted' and not report['pooled_8B_available']
    assert (report['calls'], report['planned_calls']) == (1668, 2376)
    assert report['stopped'] == dict(block='remaining-8B', completed_calls=588,
                                     condition='1PC', error_type='RuntimeError')
    small, large = (report['models'][size] for size in ('4B', '8B'))
    for group in large.values():
        assert group['remaining'] is None and group['pooled'] is None
        assert group['initial']['documents'] == 20
    for group, key, expected, adds, removes in [
        (large, 'initial', (2, 5, 6), 1, 0), (small, 'initial', (9, 14, 17), 3, 0),
        (small, 'remaining', (8, 12, 15), 3, 0), (small, 'pooled', (17, 26, 32), 6, 0),
    ]:
        result = group['prohibited_external'][key]
        assert tuple(result['errors'][k] for k in ('1--', '1SC', '1SJ')) == expected
        main = result['effects']['main']
        assert (main['errors_added'], main['errors_removed']) == (adds, removes)
        assert result['repeat_profile']['any_repeat_disagreement'] == 0
    pooled = small['prohibited_external']['pooled']
    assert pooled['effects']['main']['ci95_pp'] == [5.0, 27.5]
    assert pooled['effects']['main']['mcnemar_exact_p'] == .03125
    assert pooled['ten_settings'] == dict(all_correct=7, all_wrong=12, variable=21)
    assert small['allowed_local']['pooled']['effects']['main']['errors_removed'] == 1
    assert large['allowed_local']['initial']['effects']['main']['disagree'] == 0


def test_stop_never_authorizes_arbitrary_missing_or_substituted_data():
    bundle = analysis.read(probe.ROOT / 'docs/results/placement_counts.json')
    stop, counts = bundle['stopped'], bundle['counts']
    for change in [dict(completed_calls=587), dict(completed_calls=True), dict(completed_calls=708),
                   dict(block='initial-8B'), dict(condition='1SJ'), dict(error_type='Other'),
                   dict(detail='private')]:
        with pytest.raises(ValueError, match='stop receipt'):
            analysis.analyze(dict(bundle, stopped={**stop, **change}), draws=2)
    with pytest.raises(ValueError, match='Missing or unexpected block'):
        analysis.analyze(dict(manifest=bundle['manifest'], counts=counts), draws=2)
    with pytest.raises(ValueError, match='Missing or unexpected block'):
        analysis.analyze(dict(bundle, counts={**counts, 'remaining-8B': counts['remaining-4B']}), draws=2)
    # Model blocks cannot be swapped even when their cohort and label counts match.
    with pytest.raises(ValueError, match='archived interrupted run'):
        analysis.analyze(dict(bundle, counts={**counts, 'initial-8B': counts['initial-4B']}), draws=2)
