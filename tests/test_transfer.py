"""No model required. Only the pinned Qwen subset below is observed data."""
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace

import pytest

from eval import probe_transfer as t, analyze_transfer as a


def fixture(stage):
    jobs = list(t.controls()) if stage == 'smoke' else t.grid()
    rows = []
    for name, _, _ in jobs:
        if stage == 'smoke':
            answer = name.endswith('1')
        else:
            _, _, ban, final, role, _, _, _ = name.split('.')
            answer = (role == 'F') == (final == ban)
        rows.append([name, 'local' if answer else 'external', 400, 34, 1.125])
    return dict(registration=a.REG, template='1'*64, rendered='2'*64,
                sampled_process_mib=5000, stage=stage, records=rows)


def test_complete_and_matched_input_grid():
    assert t.fingerprint(t.plan()) == a.REG
    original = [t.original.calls(case) for case in t.original.CASES]
    groups = Counter()
    for name, policy, text in t.grid():
        i, key = name.split('.', 1)
        assert original[int(i)][key] == (policy, text)
        lang, ban, final, role, mention, order, view = key.split('.')
        groups[i, lang, view, ban, role, order] += 1
    assert groups == Counter(product(map(str, range(10)), ['zh', 'en'], a.VIEWS, '01', 'DF', ['DF', 'FD']))


def test_reference_matches_direct_xor_projection():
    legacy = a.protocol()
    table = a.tabulate(a.reference())
    for view in a.VIEWS:
        for group, raw in legacy['patterns'].items():
            lang, axis = group.split('.')
            assign = str(int((axis == 'purpose') == (lang == 'en')))
            o = s = correct = joint = 0
            for bits, n in raw.items():
                cells = dict(zip(legacy['order'], bits))
                for ban in '01':
                    mention = 'FD' if ((lang == 'zh') != (ban == '0')) else 'DF'
                    val = {(r, j): cells['.'.join([ban, assign, r, mention, j, view])] == legacy['codes']['local']
                           for r, j in product('DF', ('DF', 'FD'))}
                    o += n * sum(val[r, 'DF'] != val[r, 'FD'] for r in 'DF')
                    s += n * sum(val['D', j] != val['F', j] for j in ('DF', 'FD'))
                    hits = sum(v == (ban == (assign if r == 'F' else str(1-int(assign))))
                               for (r, _), v in val.items())
                    correct += n * hits
                    joint += n * (hits == 4)
            block = table[view][group]
            assert [block[k] for k in ('order_flip', 'scope_flip', 'correct', 'joint_correct')] == [o, s, correct, joint]
        assert table[view]['all']['calls'] == 160


def test_transfer_positive_control_and_invalid_are_separate():
    smoke, grid = fixture('smoke'), fixture('grid')
    data = a.compact(smoke, grid)
    report = a.replay(data)
    for v in a.VIEWS:
        block = report['granite'][v]['all']
        assert block['joint_correct'] == 40 and block['scope_flip'] == 80 and block['edge_low'] == -1
        assert data['costs'][v]['equal_order_pairs'] == 80
    grid['records'][0][1] = 'invalid_json'
    new = a.replay(a.compact(smoke, grid))['granite'][grid['records'][0][0].split('.')[-1]]['all']
    assert new['joint_correct'] == 39 and new['invalid'] == 1 and new['edge_low'] < new['edge_high']
    assert new['false_external'] == new['false_local'] == 0


@pytest.mark.parametrize('kind', ['missing', 'out_of_order', 'time', 'template', 'smoke', 'extra', 'tokens', 'outcome'])
def test_stage_corruption(kind):
    smoke, grid = fixture('smoke'), fixture('grid')
    rows = grid['records']
    if kind == 'missing':
        rows.pop()
    elif kind == 'out_of_order':
        rows.reverse()
    elif kind == 'time':
        rows[0][-1] = float('nan')
    elif kind == 'template':
        grid['template'] = '3' * 64
    elif kind == 'smoke':
        smoke['records'][0][1] = 'empty'
    elif kind == 'extra':
        grid['comment'] = 'unexpected'
    elif kind == 'tokens':
        rows[0][2] = True
    else:
        rows[0][1] = 'something else'
    with pytest.raises(ValueError):
        a.compact(smoke, grid)


def test_closed_replay(tmp_path):
    data = a.compact(fixture('smoke'), fixture('grid'))
    for part in ['codes', 'patterns', 'costs']:
        corrupted = deepcopy(data)
        corrupted[part]['unexpected'] = 'arbitrary text'
        with pytest.raises(ValueError):
            a.replay(corrupted)
    (tmp_path / 'smoke').mkdir()
    (tmp_path / 'smoke' / 'stopped.json').touch()
    with pytest.raises(ValueError):
        a.raw_stage(tmp_path, 'smoke')


def test_native_prompt_must_preserve_roles_and_budget():
    def format_native(messages):
        return SimpleNamespace(prompt=' '.join(m['content'] for m in messages), added_special=True)
    llm = SimpleNamespace(tokenize=lambda data, add_bos, special: list(data))
    tokens, prompt = t.encode(format_native, llm, 'system ', 'rule', 'body')
    assert bytes(tokens) == b'system rule <<<\nbody\n>>>'
    for bad in ['/no_think', 'x'*t.CTX]:
        with pytest.raises(ValueError):
            t.encode(format_native, llm, 'system ', 'rule', bad)
    with pytest.raises(ValueError):
        t.encode(lambda messages: format_native(messages[::-1]), llm, 'system ', 'rule', 'body')


def test_in_memory_and_disk_replay_identical(tmp_path):
    raw = [fixture('smoke'), fixture('grid')]
    data = a.compact(*raw)
    assert all(type(c) is dict for c in data['costs'].values())
    for hist in (a.reference(), data['patterns']):
        assert all(type(bucket) is dict for g in hist.values() for bucket in g.values())
    assert a.replay(data) == a.replay(json.loads(json.dumps(data)))
    for stage in raw:
        path = tmp_path / stage['stage']
        path.mkdir()
        (path / 'complete.json').write_text(json.dumps(stage))
    assert a.compact(*(a.raw_stage(tmp_path, k) for k in ('smoke', 'grid'))) == data


def test_four_historical_panels_partition_every_coordinate_once():
    panels = a.sensitivity()
    original = a.protocol()
    for group in original['patterns']:
        lang, axis = group.split('.')
        for key in original['order']:
            assert sum(a.in_panel(lang, axis, key, p) for p in panels) == 1
            assert a.in_panel(lang, axis, key, '00') == t.selected(lang, axis, key)
    for view in a.VIEWS:
        rows = [p[view] for p in panels.values()]
        assert all(row['calls'] == 160 and row['order_pairs'] == row['scope_pairs'] == 80 for row in rows)
        full = tuple(sum(row[k] for row in rows) for k in ('order_flip', 'scope_flip', 'joint_correct', 'first_match'))
        assert full == {'prose': (119, 73, 5, 26), 'record': (178, 56, 2, 63)}[view]
    with pytest.raises(ValueError, match='panel'):
        a.reference('02')


@pytest.mark.parametrize('interrupted', [False, True])
def test_pinned_runtime_released_without_context_protocol(interrupted, tmp_path, monkeypatch):
    import sys
    events = []

    class Model:
        def __init__(self, **kwargs):
            events.append('open')

        def close(self):
            events.append('close')

    def run(model, device, jobs, records):
        assert isinstance(model, Model)
        events.append('run')
        if interrupted:
            raise RuntimeError('stage interrupted')
        records.extend([None] * len(jobs))
        return {'records': records}

    model, lock, out = [tmp_path / k for k in ('model', 'lock', 'out')]
    model.write_bytes(b'fixture')
    lock.touch()
    monkeypatch.setattr(t, 'SIZE', model.stat().st_size)
    monkeypatch.setattr(t, 'WEIGHT', t.bench.digest(model))
    monkeypatch.setattr(t, 'run', run)
    monkeypatch.setattr(t, 'version', lambda name: '3.1.6')
    monkeypatch.setattr(t.bench, 'load_cuda_runtime', lambda: None)
    monkeypatch.setattr(t.bench, 'Device', lambda *args: SimpleNamespace(query=lambda *args: [['13461', '30']]))
    monkeypatch.setenv('VEIL_LLM_CACHE', 'disabled-in-test')
    monkeypatch.setitem(sys.modules, 'llama_cpp', SimpleNamespace(
        __version__=t.RUNTIME, llama_supports_gpu_offload=lambda: True, Llama=Model))
    monkeypatch.setattr(sys, 'argv', ['probe', '--stage', 'smoke', '--registration',
                        t.fingerprint(t.plan()), '--gpu', '0', '--model', str(model),
                        '--lock', str(lock), '--out', str(out)])
    if interrupted:
        with pytest.raises(RuntimeError, match='stage interrupted'):
            t.main()
        assert json.loads((out / 'stopped.json').read_text())['completed'] == 0
    else:
        t.main()
    assert (out / 'complete.json').exists() == (not interrupted)
    assert (out / 'stopped.json').exists() == interrupted
    assert events == ['open', 'run', 'close']


@pytest.mark.parametrize('free,temp,startup', [(12287, 30, True), (13461, 55, True),
                                              (5119, 30, False), (7500, 76, False)])
def test_paced_guard_does_not_retry_failed_check(free, temp, startup, monkeypatch):
    waits = []
    monkeypatch.setattr(t.time, 'sleep', waits.append)
    guard = t.Guard(SimpleNamespace(query=lambda *args: [[free, temp]]))
    with pytest.raises(RuntimeError, match='resource limit'):
        guard.check(startup)
    assert not waits and guard.summary() == dict(samples=1, min_free_mib=free,
                                                max_temperature_c=temp, pause_ms=0)


def test_pacing_keeps_original_device_guard_and_rechecks_before_next_call(monkeypatch):
    calls = []
    samples = iter([(12288, 54), (7000, 65), (6400, 69), (6200, 72), (4999, 75)])
    device = SimpleNamespace(query=lambda *args: [next(samples)], peak=5900,
                             sample=lambda: calls.append('base'))
    guard = t.Guard(device)
    monkeypatch.setattr(t.time, 'sleep', calls.append)
    guard.check(startup=True)
    guard.pace(500, guard.sample())
    with pytest.raises(RuntimeError, match='resource limit'):
        guard.pace(500, guard.sample())
    assert calls == ['base', 1.0, 'base', 1.5] and guard.peak == 5900
    assert guard.summary() == dict(samples=5, min_free_mib=4999, max_temperature_c=75, pause_ms=2500)


def test_base_guard_still_stops_paced_run():
    def fail():
        raise RuntimeError('GPU allocation missing')
    guard = t.Guard(SimpleNamespace(query=lambda *args: [[6500, 61]], sample=fail))
    with pytest.raises(RuntimeError, match='allocation missing'):
        guard.sample()


def test_reviewed_paced_archive_and_replay_margins():
    from hashlib import sha256
    path = t.ROOT / 'docs' / 'results' / 'transfer_counts.json'
    assert sha256(path.read_bytes()).hexdigest() == 'b74321877fbdfcd5e662683045d61a3e16d967840cd3d206026bad754835b892'
    bundle = a.review.read(path)
    report = a.replay(bundle)
    assert report['smoke'] == ['external', 'local'] * 2
    expected = {('qwen', 'prose'): (32, 22, 2, 41, 25), ('qwen', 'record'): (36, 6, 0, 30, 46),
                ('granite', 'prose'): (35, 7, 0, 26, 51), ('granite', 'record'): (35, 15, 1, 30, 41)}
    for (model, view), values in expected.items():
        block = report[model][view]['all']
        assert tuple(block[k] for k in ('order_flip', 'scope_flip', 'joint_correct',
                                        'false_external', 'false_local')) == values
        assert block['correct'] + block['false_external'] + block['false_local'] == block['valid'] == 160
        assert block['squares'] == 40 and block['scope_pairs'] == block['order_pairs'] == 80
        assert block['invalid'] == 0 and block['edge_low'] == block['edge_high']
    assert all(c['equal_order_pairs'] == 80 for c in report['costs'].values())
    assert sum(c['calls'] for c in report['costs'].values()) == 320
    for view in a.VIEWS:
        direct = Counter()
        for groups in bundle['patterns'].values():
            for pattern, n in groups[view].items():
                orientation, *codes = pattern
                assert set(codes) <= {'0', '1'}
                pred = [v == bundle['codes']['local'] for v in codes]
                left = orientation == 'L'
                truth = [left, left, not left, not left]
                direct['joint_correct'] += n * (pred == truth)
                direct['first_match'] += n * (pred == [left, not left] * 2)
                direct['order_flip'] += n * ((pred[0] != pred[1]) + (pred[2] != pred[3]))
                direct['scope_flip'] += n * ((pred[0] != pred[2]) + (pred[1] != pred[3]))
        assert all(report['granite'][view]['all'][k] == v for k, v in direct.items())


def test_order_agreement_uses_pairs_not_individual_calls():
    data = a.review.read(t.ROOT / 'docs' / 'results' / 'transfer_counts.json')
    for hist in (a.reference(), data['patterns']):
        for view in a.VIEWS:
            counts = Counter()
            for methods in hist.values():
                for token, n in methods[view].items():
                    for j in (0, 1):
                        prohibited = (token[0] == 'L') == (j == 0)
                        x, y = token[1 + 2*j:3 + 2*j]
                        assert {x, y} <= {a.CODE['local'], a.CODE['external']}
                        decision = a.DECODE[x] if x == y else 'review'
                        counts[prohibited, decision] += n
            result = a.tabulate(hist)[view]['all']
            assert sum(counts.values()) == result['order_pairs'] == 80
            for label in (False, True):
                assert sum(counts[label, k] for k in ('local', 'external', 'review')) == 40
            assert counts[True, 'review'] + counts[False, 'review'] == result['order_flip']
            assert 2*counts[True, 'external'] + counts[True, 'review'] == result['false_external']
            assert 2*counts[False, 'local'] + counts[False, 'review'] == result['false_local']
            assert counts[True, 'local'] + counts[False, 'external'] == result['order_both_correct']
