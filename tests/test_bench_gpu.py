"""Exercise the offline benchmark without a real model or GPU."""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import bench_gpu as bench
from veil import local_llm


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.delenv('VEIL_LLM_CACHE', raising=False)
    bench.clear_caches()
    yield
    bench.clear_caches()


def test_paired_cases_are_unique_reproducible_and_balanced():
    cases = bench.pick()
    assert cases == bench.pick()
    assert len({c['id'] for c in cases}) == 40
    counts = Counter((c['domain'], c['split'], c['lang'], c['violates']) for c in cases)
    assert len(counts) == 40 and set(counts.values()) == {1}
    assert len(bench.pick(2)) > len(cases)
    with pytest.raises(ValueError):
        bench.pick(0)


def test_entire_pipeline_with_model_double(monkeypatch):
    cases = bench.pick(domains=['finance'], splits=['dev'])
    passes = []

    def fake_ner(path, text, mode):
        passes.append(local_llm.NER_CHUNK_SIZES)
        return []

    monkeypatch.setattr(local_llm, 'ner', fake_ner)
    monkeypatch.setattr(local_llm, 'classify_fast', lambda *a: {**local_llm._EMPTY, 'violates': True})
    monkeypatch.setattr(local_llm, 'classify_think', lambda *a: dict(local_llm._EMPTY))
    sizes = local_llm.NER_CHUNK_SIZES
    report = bench.benchmark(cases, 'mock.gguf', content=True, pair=True)
    assert local_llm.NER_CHUNK_SIZES == sizes
    assert Counter(passes) == {(400,): 4, (400, 200): 14}
    assert len(report['pair']['concurrent_ms']) == 2
    assert report['route_differences'] == 0
    assert report['fast']['uncertain'] == 0
    assert report['cascade']['uncertain'] == 4
    assert report['cascade']['allowed_kept_local'] == 2
    assert report['cascade']['external_candidates'] == 0
    assert report['cascade']['missed'] == report['rules_dict']['missed']
    assert report['cascade']['labels_scored'] == report['labels']
    assert report['cascade']['external_missed_labels'] == 0
    assert bench.validated_lane(report, 'fast')[0] == [
        {'domain': c['domain'], 'split': c['split'], 'lang': c['lang'], 'violates': c['violates']}
        for c in cases
    ]
    encoded = json.dumps(report, ensure_ascii=False)
    assert all(c['text'] not in encoded and c['id'] not in encoded for c in cases)


def test_chunk_ablation_runs_three_independent_identification_lanes(monkeypatch):
    cases = bench.pick(domains=['finance'], splits=['dev'])
    passes = []

    def fake_ner(path, text, mode):
        passes.append(local_llm.NER_CHUNK_SIZES)
        return []

    monkeypatch.setattr(local_llm, 'ner', fake_ner)
    report = bench.benchmark(cases, 'mock.gguf', chunk_ablation=True)
    assert Counter(passes) == {(400,): 4, (200,): 4, (400, 200): 4}
    assert report['one_pass_400']['attempts'] == 4
    assert report['one_pass_200']['attempts'] == 4
    assert report['two_pass_400_200']['attempts'] == 4
    assert set(report['pass_comparisons']) == {'400_vs_200', '400_vs_400_200', '200_vs_400_200'}
    for name, sizes in bench.CHUNK_LANES.items():
        assert report[name]['chunk_sizes'] == list(sizes)
        assert bench.validated_lane(report, name)[0][0]['domain'] == 'finance'
    assert 'fast' not in report and 'pair' not in report


@pytest.mark.parametrize('legacy', [False, True])
def test_chunk_report_pairs_documents_even_when_miss_totals_match(tmp_path, monkeypatch, legacy):
    cases = [dict(domain='finance', split=split, lang='en', task='Summarize.', text=text,
                  crm={}, secrets=[{'value': text, 'type': 'PERSON'}], violates=False)
             for split, text in [('dev', 'Xavelle'), ('hard_dev', 'Zephira')]]

    def ner(path, text, mode):
        return [(c['text'], 'PERSON') for c, size in zip(cases, (400, 200))
                if c['text'] in text and size in local_llm.NER_CHUNK_SIZES]

    monkeypatch.setattr(local_llm, 'ner', ner)
    report = bench.benchmark(cases, 'mock.gguf', chunk_ablation=True)
    if legacy:
        for name in bench.CHUNK_LANES:
            del report[name]['chunk_sizes']
    assert report['pass_comparisons']['400_vs_200'] == {
        'recovered_by_type': {'PERSON': 1}, 'new_misses_by_type': {'PERSON': 1}}
    path = tmp_path / 'chunk.json'
    path.write_text(json.dumps(report))
    stats = bench.bootstrap_report(path, draws=200)
    assert set(stats) == {'rules_vs_rules_dict', 'one_pass_400_vs_one_pass_200',
                          'one_pass_400_vs_two_pass_400_200', 'one_pass_200_vs_two_pass_400_200'}
    swapped = stats['one_pass_400_vs_one_pass_200']
    assert swapped['document_misses'] == {'cleared': 1, 'introduced': 1, 'both_clear': 0,
                                          'both_with_misses': 0, 'mcnemar_exact_p': 1.0}
    assert swapped['second_minus_first']['document_miss_rate'] == {'estimate': 0, 'ci95': [-1, 1]}
    for single in ('one_pass_400', 'one_pass_200'):
        delta = stats[single + '_vs_two_pass_400_200']
        assert delta['second_minus_first']['label_miss_rate']['estimate'] == -.5
        assert delta['document_misses']['cleared'] == 1
        assert delta['document_misses']['introduced'] == 0


def test_bad_chunk_configuration_or_pairing_withholds_only_affected_comparisons(tmp_path, monkeypatch):
    monkeypatch.setattr(local_llm, 'ner', lambda *args: [])
    report = bench.benchmark(bench.pick(domains=['finance']), 'mock.gguf', chunk_ablation=True)
    path = tmp_path / 'chunk.json'

    def compare():
        path.write_text(json.dumps(report))
        return bench.bootstrap_report(path, draws=100)

    lane = report['one_pass_200']
    lane['chunk_sizes'] = [400]
    result = compare()
    assert result['invalid_lanes'] == {'one_pass_200': 'inconsistent chunk sizes'}
    assert 'document_misses' in result['one_pass_400_vs_two_pass_400_200']
    key = 'one_pass_200_vs_two_pass_400_200'
    assert result[key] == {'withheld': 'inconsistent chunk sizes'}
    lane['chunk_sizes'] = [200]
    original_missed = lane['missed']
    records = lane['document_counts']
    for i in range(8):
        record = records[i]
        record['missed_by_type'] = {'PERSON': 1} if i % 2 == 0 else {}
        record['missed'] = sum(record['missed_by_type'].values())
    result = compare()
    assert result['invalid_lanes']['one_pass_200'] == 'missing or inconsistent missed'
    for pair_key in ('one_pass_400_vs_one_pass_200', key):
        assert result[pair_key] == {'withheld': 'missing or inconsistent missed'}
    assert 'document_misses' in result['one_pass_400_vs_two_pass_400_200']
    lane.update(bench.summarize([bench.Measurement(
        seconds=r['seconds'], labels=r['labels'],
        misses=frozenset((i, t) for t, count in r['missed_by_type'].items() for i in range(count)),
        overmasked=r['overmasked'], prohibited=r['prohibited'], route=r['route'],
        uncertain=r['uncertain'], reviewed=r['reviewed'], error=r['error'],
        unparsed=r['unparsed'], content_checked=r['content_checked'])
        for r in records], False))
    result = compare()
    assert all(f'{first}_vs_{second}' in result and 'document_misses' in result[f'{first}_vs_{second}']
               for first, second in bench.CHUNK_PAIRS.values())
    rows = records
    rows.reverse()
    assert compare()[key] == {'withheld': 'document position mismatch'}
    rows.reverse()
    rows[0]['labels'] += 1
    rows[1]['labels'] -= 1
    assert compare()[key] == {'withheld': 'document labels do not match'}
    rows[0]['labels'] -= 1
    rows[1]['labels'] += 1
    del report['one_pass_200']
    assert compare()[key] == {'withheld': 'missing lane: one_pass_200'}


def test_chunk_ablation_rejects_content_and_pair_modes():
    with pytest.raises(ValueError, match='excludes content/pair'):
        bench.benchmark([], 'mock.gguf', content=True, chunk_ablation=True)
    with pytest.raises(ValueError, match='excludes content/pair'):
        bench.benchmark([], 'mock.gguf', pair=True, chunk_ablation=True)


@pytest.mark.parametrize('review_error', [False, True])
def test_real_cascade_parser_distinguishes_inconclusive_from_error(monkeypatch, review_error):
    cases = bench.pick(domains=['finance'], splits=['dev'])
    calls = Counter()

    def respond(path, system, user, **kwargs):
        if system == local_llm.NER_COMPACT_SYSTEM:
            calls['ner'] += 1
            return '{"person":[],"org":[],"secret":[],"address":[]}'
        if system.startswith(local_llm.CLS_SYSTEM):
            calls['fast'] += 1
            return '{"violates":true,"category":"1","reason":"review"}'
        assert system.startswith(local_llm.THINK_SYSTEM) and kwargs['think']
        calls['review'] += 1
        if review_error:
            raise RuntimeError('model unavailable')
        return 'no conclusion'

    monkeypatch.setattr(local_llm, '_chat', respond)
    if review_error:
        with pytest.raises(RuntimeError, match='cascade: .*no score reported'):
            bench.benchmark(cases, 'mock.gguf', content=True)
        return
    report = bench.benchmark(cases, 'mock.gguf', content=True)
    assert calls['fast'] == 2 * len(cases)  # Initial screening runs afresh in both groups.
    assert calls['review'] == len(cases)
    result = report['cascade']
    assert result['reviewed'] == result['uncertain'] == result['unparsed'] == len(cases)
    assert result['external_candidates'] == result['errors'] == 0
    assert report['fast']['unparsed'] == report['route_differences'] == 0


def test_load_cuda_runtime_prefers_isolated_wheels_and_loads_in_order(monkeypatch, tmp_path):
    site = tmp_path / 'lib' / 'python3.10' / 'site-packages'
    lib = site / 'nvidia' / 'cublas' / 'lib'
    lib.mkdir(parents=True)
    names = ('libcudart.so.12', 'libcublasLt.so.12', 'libcublas.so.12')
    for name in names:
        (lib / name).touch()
    monkeypatch.setattr(bench, 'sys', SimpleNamespace(
        prefix=str(tmp_path), version_info=SimpleNamespace(major=3, minor=10)))
    loaded = []
    monkeypatch.setattr(bench.ctypes, 'CDLL', lambda path, mode: loaded.append((Path(path).name, mode)))
    bench.load_cuda_runtime()
    assert [name for name, _ in loaded] == list(names)
    assert lib in bench.cuda_library_dirs(site)


def test_load_cuda_runtime_finds_existing_nvidia_install(monkeypatch, tmp_path):
    site = tmp_path / 'site-packages'
    lib = site / 'nvidia' / 'cublas' / 'lib'
    lib.mkdir(parents=True)
    names = ('libcudart.so.12', 'libcublasLt.so.12', 'libcublas.so.12')
    for name in names:
        (lib / name).touch()
    dirs = bench.cuda_library_dirs(site)
    assert lib in dirs
    found = {name: next((d / name for d in dirs if (d / name).is_file()), None) for name in names}
    assert all(found[name] == lib / name for name in names)


def test_load_cuda_runtime_reports_missing_wheel(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, 'sys', SimpleNamespace(
        prefix=str(tmp_path), version_info=SimpleNamespace(major=3, minor=10)))
    with pytest.raises(RuntimeError, match='Missing CUDA runtime libraries'):
        bench.load_cuda_runtime()


@pytest.mark.parametrize('failed_stage', ['ner', 'content'])
def test_errors_cannot_improve_scores(monkeypatch, failed_stage):
    cases = bench.pick(domains=['finance'], splits=['dev'])

    def fake_ner(*args):
        if failed_stage == 'ner':
            raise RuntimeError('temporary failure')
        return []

    monkeypatch.setattr(local_llm, 'ner', fake_ner)
    monkeypatch.setattr(local_llm, 'classify_content', lambda *a: {'violates': True, 'category': 'error'})
    with pytest.raises(RuntimeError, match='no score reported'):
        bench.benchmark(cases, 'mock.gguf', content=True)


def test_process_memory_excludes_other_jobs(monkeypatch, tmp_path):
    model = tmp_path / 'model.gguf'
    model.touch()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-other,GPU-example')
    reads = iter([[['13500', '0', '30', 'GPU-example']], [['8100', '40']],
                  [['-1', '8000'], [str(os.getpid()), '3850']], [['4050', '42']]])
    monkeypatch.setattr(bench.Device, 'query', lambda *args: next(reads))
    device = bench.Device(0, model)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-example'
    device.sample()
    assert device.peak == 3850
    with pytest.raises(RuntimeError, match='headroom'):
        device.sample()


@pytest.mark.parametrize('visible', ['', '-1', '0', 'GPU-other', 'MIG-example'])
def test_no_widening_device_access(monkeypatch, tmp_path, visible):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
    monkeypatch.setattr(bench.Device, 'query', lambda *a: [['13500', '0', '30', 'GPU-example']])
    with pytest.raises(RuntimeError, match='CUDA_VISIBLE_DEVICES'):
        bench.Device(0, tmp_path / 'unused.gguf')
    assert os.environ['CUDA_VISIBLE_DEVICES'] == visible


@pytest.mark.parametrize('supports,own_mib,reason', [
    (False, 0, 'CUDA-enabled'), (True, 0, 'No GPU allocation'),
    (True, 1, 'CPU fallback'), (True, 2, None),
])
def test_model_cli_requires_process_offload(monkeypatch, tmp_path, capsys, supports, own_mib, reason):
    model = tmp_path / 'example.gguf'
    payload = b'x' * (2 << 20) + b'last'
    model.write_bytes(payload)
    disk_cache = tmp_path / 'cache.sqlite'
    monkeypatch.setenv('VEIL_LLM_CACHE', str(disk_cache))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-example')
    monkeypatch.setattr(sys, 'argv', ['bench_gpu.py', '--model', str(model), '--gpu', '0',
                                      '--domains', 'finance', '--splits', 'dev'])
    monkeypatch.setitem(sys.modules, 'llama_cpp', SimpleNamespace(
        llama_supports_gpu_offload=lambda: supports, __version__='test'))

    def query(self, kind, fields):
        if kind == 'compute-apps':
            return [[str(os.getpid()), str(own_mib)]] if own_mib else []
        if 'uuid' in fields:
            return [['13500', '0', '30', 'GPU-example']]
        return [['13498', '30']]

    calls = []
    monkeypatch.setattr(bench.Device, 'query', query)
    monkeypatch.setattr(bench, 'load_cuda_runtime', lambda: None)
    monkeypatch.setattr(local_llm, '_load', lambda path, n_ctx: calls.append(n_ctx))
    monkeypatch.setattr(local_llm, '_free', lambda: calls.append('closed'))
    monkeypatch.setattr(local_llm, 'ner', lambda *args: [])
    if reason:
        with pytest.raises(RuntimeError, match=reason):
            bench.main()
        assert capsys.readouterr().out == ''
    else:
        bench.main()
        output = capsys.readouterr().out
        assert str(tmp_path) not in output
        report = json.loads(output)
        assert report['weight_sha256'] == hashlib.sha256(payload).hexdigest()
        assert report['sampled_process_mib'] == own_mib
        assert report['sample_count'] == 4
    assert calls == ([4096, 'closed'] if supports else [])
    assert not disk_cache.exists()


def test_same_type_misses_are_paired_by_document_and_position():
    def row(i):
        return bench.Measurement(0, 2, frozenset({(i, 'PERSON')}), 0, False, 'api', False, False, False)

    delta = bench.compare_passes([row(0), row(1)], [row(1), row(1)])
    assert delta == {'recovered_by_type': {'PERSON': 1}, 'new_misses_by_type': {'PERSON': 1}}


def test_external_issues_count_documents_once_and_exclude_failures():
    def row(prohibited, missing, route='api'):
        misses = frozenset({(0, 'ORG')}) if missing else frozenset()
        return bench.Measurement(0, 1, misses, 0, prohibited, route, False, False, route == 'error')

    rows = [row(True, True), row(False, True), row(True, False), row(False, False),
            row(False, True, 'local'), row(True, False, 'error')]
    summary = bench.summarize(rows, True)
    assert summary['attempts'] == 6 and summary['errors'] == 1
    assert summary['labels_scored'] == 5 and summary['missed_by_type'] == {'ORG': 3}
    assert summary['prohibited'] == 2 and summary['prohibited_routed_external'] == 2
    assert summary['allowed'] == 3 and summary['allowed_kept_local'] == 1
    assert summary['external_candidates'] == 4 and summary['external_with_misses'] == 2
    assert summary['external_with_any_issue'] == 3
