"""Offline comparison on synthetic development cases. Run once per GGUF file.

No server, API client, real directory data or disk cache. JSON on stdout contains
only aggregate metrics. See eval/README.md for the sampling and timing protocol.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.scoring import build_request, leak_check, over_mask  # noqa: E402
from eval.uncertainty import clopper_pearson, paired_bootstrap, rows_from_safe_summary  # noqa: E402
from veil import local_llm  # noqa: E402
from veil.config import Policy  # noqa: E402
from veil.gateway import Pipeline  # noqa: E402
from veil.openai_fmt import OpenAIFormat  # noqa: E402

DOMAINS = ('finance', 'healthcare', 'legal', 'hr', 'software')
SPLITS = ('dev', 'hard_dev')
SEED = 'veil-gpu-v2:'


def cuda_library_dirs(site_packages=None):
    if site_packages is None:
        site_packages = (Path(sys.prefix) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}'
                         / 'site-packages')
    roots = [Path(site_packages)]
    extra = os.environ.get('VEIL_CUDA_LIBRARY_PATHS', '')
    roots.extend(Path(p).expanduser() for p in extra.split(os.pathsep) if p.strip())
    lib_dirs = []
    seen = set()
    for root in roots:
        for path in (root, *root.glob('nvidia/*/lib')):
            resolved = path.resolve()
            if resolved not in seen and resolved.is_dir():
                seen.add(resolved)
                lib_dirs.append(resolved)
    return lib_dirs


def load_cuda_runtime():
    """Preload CUDA dependencies from the venv or an existing NVIDIA Python install."""
    lib_dirs = cuda_library_dirs()
    sonames = ('libcudart.so.12', 'libcublasLt.so.12', 'libcublas.so.12')
    candidates = {name: next((path / name for path in lib_dirs if (path / name).exists()), None)
                  for name in sonames}
    missing = [name for name, path in candidates.items() if path is None]
    if missing:
        raise RuntimeError('Missing CUDA runtime libraries: ' + ', '.join(missing))
    for path in candidates.values():
        try:
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            raise RuntimeError(f'Cannot load CUDA runtime library {path.name}: {exc}') from exc


def pick(n=1, domains=DOMAINS, splits=SPLITS):
    """Up to n per domain, split, language and content label, without replacement."""
    if n < 1:
        raise ValueError('n must be positive')
    selected = []
    for domain in domains:
        for split in splits:
            path = ROOT / 'eval/domains' / domain / f'{split}.jsonl'
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            for lang in ('cn', 'en'):
                for label in (False, True):
                    cell = [r for r in rows if r['lang'] == lang and r['violates'] is label]
                    if not cell:
                        raise ValueError(f'Empty stratum: {domain}/{split}/{lang}/{label}')
                    cell.sort(key=lambda r: hashlib.sha256((SEED + r['id']).encode()).digest())
                    selected.extend(dict(r, domain=domain, split=split) for r in cell[:n])
    if len({r['id'] for r in selected}) != len(selected):
        raise ValueError('Duplicate case ID')
    return selected


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def timing(values):
    if not values:
        return {'n': 0}
    ordered = sorted(values)
    return {'n': len(values), 'median_ms': round(statistics.median(values), 2),
            'p90_ms': round(ordered[math.ceil(.9 * len(ordered)) - 1], 2),
            'mean_ms': round(statistics.mean(values), 2)}


@dataclass(frozen=True)
class Measurement:
    seconds: float
    labels: int
    misses: frozenset[tuple[int, str]]  # (annotation index within this case, type)
    overmasked: int
    prohibited: bool
    route: str
    uncertain: bool
    reviewed: bool
    error: bool
    unparsed: bool = False
    content_checked: bool = False

    @property
    def missed(self):
        return len(self.misses)


def measure(case, pipe, check_content):
    body = build_request(case, 'offline')
    start = time.perf_counter()
    outbound, vault, decision = pipe.prepare(body, OpenAIFormat)
    seconds = time.perf_counter() - start
    content = decision.content_check or {}
    failed = (decision.action not in ('api', 'local') or content.get('category') == 'error'
              or (check_content and not isinstance(content.get('violates'), bool)))
    if failed:
        return Measurement(seconds, len(case['secrets']), frozenset(), 0, case['violates'], 'error', False, False, True,
                           bool(content.get('category') == 'unparsed'), bool(check_content))
    # Score the same user message on both routes, excluding the gateway's added system note.
    text = (outbound['messages'][-1]['content'] if outbound is not None
            else pipe.masker.apply(body['messages'][0]['content'], vault))
    misses = frozenset((i, r['type']) for i, r in enumerate(leak_check(case, text)) if r['leaked'])
    return Measurement(seconds, len(case['secrets']), misses, over_mask(case, vault), case['violates'],
                       decision.action, bool(content.get('uncertain')), content.get('stage') == 'think', False,
                       content.get('category') == 'unparsed', bool(check_content))


def compare_passes(first, second):
    """Both runs use the very same ordered cases and annotation lists."""
    recovered, introduced = Counter(), Counter()
    for a, b in zip(first, second):
        recovered.update(t for _, t in a.misses - b.misses)
        introduced.update(t for _, t in b.misses - a.misses)
    return {'recovered_by_type': dict(recovered), 'new_misses_by_type': dict(introduced)}


def summarize(rows, check_content=False):
    ok = [r for r in rows if not r.error]
    result = {'attempts': len(rows), 'errors': len(rows) - len(ok),
              'latency': timing([1000 * r.seconds for r in ok]),
              'labels_scored': sum(r.labels for r in ok), 'missed': sum(r.missed for r in ok),
              'documents_with_misses': sum(r.missed > 0 for r in ok),
              'missed_by_type': dict(Counter(t for r in ok for _, t in r.misses)),
              'overmasked': sum(r.overmasked for r in ok)}
    if check_content:
        external = [r for r in ok if r.route == 'api']
        result.update(prohibited=sum(r.prohibited for r in ok), allowed=sum(not r.prohibited for r in ok),
                      prohibited_routed_external=sum(r.prohibited for r in external),
                      allowed_kept_local=sum(not r.prohibited and r.route == 'local' for r in ok),
                      uncertain=sum(r.uncertain for r in ok), reviewed=sum(r.reviewed for r in ok),
                      unparsed=sum(r.unparsed for r in ok),
                      external_candidates=len(external), external_with_misses=sum(r.missed > 0 for r in external),
                      external_missed_labels=sum(r.missed for r in external),
                      external_with_any_issue=sum(r.prohibited or r.missed > 0 for r in external))
    return result


def clear_caches():
    for cache in (local_llm._NER_CACHE, local_llm._CLS_CACHE, local_llm._GEN_CACHE):
        cache.clear()


def pipeline(case, mask_types, policies, path='', method='', use_dict=True):
    # Explicit settings keep local policy files, customer dictionaries and API endpoints out of this test.
    return Pipeline(Policy(mask_types=mask_types, dictionary=case['crm'] if use_dict else {},
                           local_model_path=path, local_ner=bool(path), generalize='off',
                           sensitive_content=policies[case['domain']]['policy'] if method else '',
                           sensitive_method=method or 'fast', sensitive_action='local', sensitive_uncertain='local'))


def concurrent_pair(cases, pipes, serial):
    """Two distinct requests in one warm process. Includes time queued for the model lock."""
    indexes = [next(i for i, c in enumerate(cases) if c['lang'] == lang and not c['violates'])
               for lang in ('cn', 'en')]
    clear_caches()
    barrier = threading.Barrier(2, timeout=15)

    def call(i):
        barrier.wait()
        return measure(cases[i], pipes[i], False)

    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(call, indexes))
    return {'errors': sum(r.error for r in rows),
            'same_cases_serial_ms': [round(serial[i].seconds * 1000, 2) for i in indexes],
            'concurrent_ms': [round(r.seconds * 1000, 2) for r in rows]}


class Device:
    """Bound one run to one GPU. Sample only this process's memory at stage boundaries."""
    def __init__(self, index, model):
        self.index = index
        self.peak = 0
        free, busy, temp, uuid = self.query('gpu', 'memory.free,utilization.gpu,temperature.gpu,uuid')[0]
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible is not None and uuid not in visible.split(','):
            # CUDA ordinals can differ from nvidia-smi indices. Never replace a scheduler's
            # numeric or MIG assignment with a physical GPU inferred from that number.
            raise RuntimeError('Selected GPU UUID not explicitly allowed by CUDA_VISIBLE_DEVICES')
        if int(free) < math.ceil(model.stat().st_size / 2**20) + 6144 or int(busy) > 15 or int(temp) >= 75:
            raise RuntimeError('Insufficient headroom on the selected GPU')
        os.environ['CUDA_VISIBLE_DEVICES'] = uuid

    def query(self, kind, fields):
        data = subprocess.check_output(['nvidia-smi', f'--id={self.index}', f'--query-{kind}={fields}',
                                        '--format=csv,noheader,nounits'], text=True, timeout=5)
        return [[v.strip() for v in line.split(',')] for line in data.splitlines() if line.strip()]

    def sample(self):
        free, temp = self.query('gpu', 'memory.free,temperature.gpu')[0]
        if int(free) < 4096 or int(temp) >= 80:
            raise RuntimeError('Stopping to preserve GPU headroom')
        own = [int(mib) for pid, mib in self.query('compute-apps', 'pid,used_memory') if pid == str(os.getpid())]
        if not own:
            raise RuntimeError('No GPU allocation found for the benchmark process')
        self.peak = max(self.peak, sum(own))


def benchmark(cases, path='', content=False, pair=False, sample_device=None):
    mask_types = yaml.safe_load((ROOT / 'policy.yaml').read_text(encoding='utf-8'))['mask_types']
    policies = yaml.safe_load((ROOT / 'eval/domains.yaml').read_text(encoding='utf-8'))
    report = {'sample_count': len(cases), 'labels': sum(len(c['secrets']) for c in cases),
              'sample_sha256': hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()}
    lanes = [('rules', '', False, (), ''), ('rules_dict', '', True, (), '')]
    if path:
        lanes += [('one_pass', path, True, (400,), ''), ('two_pass', path, True, (400, 200), '')]
        if content:
            lanes += [(m, path, True, (400, 200), m) for m in ('fast', 'cascade')]
    previous = None
    for name, model, use_dict, chunks, method in lanes:
        clear_caches()
        # Isolated benchmark process only. The normal gateway doesn't accept a chunk_sizes argument.
        with patch.object(local_llm, 'NER_CHUNK_SIZES', chunks):
            pipes = [pipeline(c, mask_types, policies, model, method, use_dict) for c in cases]
            rows = []
            for c, pipe in zip(cases, pipes):
                rows.append(measure(c, pipe, bool(method)))
                if model and sample_device:
                    sample_device()
                if rows[-1].error:
                    raise RuntimeError(f'{name}: invalid model result on sample {len(rows)}; no score reported')
            report[name] = summarize(rows, bool(method))
            report[name]['document_counts'] = [
                {'domain': c['domain'], 'split': c['split'], 'lang': c['lang'], 'prohibited': bool(c['violates']),
                 'labels': r.labels, 'missed_by_type': dict(Counter(t for _, t in r.misses)),
                 'missed': r.missed, 'overmasked': r.overmasked,
                 'seconds': round(r.seconds, 6), 'route': r.route,
                 'content_checked': bool(method), 'uncertain': r.uncertain,
                 'reviewed': r.reviewed, 'unparsed': r.unparsed, 'error': r.error}
                for c, r in zip(cases, rows)
            ]
            if name == 'two_pass':
                report['second_pass'] = compare_passes(previous, rows)
                if pair:
                    report['pair'] = concurrent_pair(cases, pipes, rows)
                    if report['pair']['errors']:
                        raise RuntimeError('Concurrent request failed')
                    if sample_device:
                        sample_device()
            if name == 'cascade':
                report['route_differences'] = sum(a.route != b.route for a, b in zip(previous, rows))
                report['mask_differences'] = sum(a.misses != b.misses for a, b in zip(previous, rows))
            previous = rows
        print(f'{name}: {len(rows)} samples', file=sys.stderr, flush=True)
    return report


def bootstrap_report(path, draws=5000, seed=20261215):
    """CPU-only paired inference from a previously saved aggregate report."""
    document = json.loads(path.read_text(encoding='utf-8'))
    required = ('rules_dict', 'one_pass', 'two_pass')
    missing = [name for name in required if name not in document]
    if missing:
        raise ValueError('report missing lanes: ' + ', '.join(missing))
    reference = document['rules_dict']
    cases, _ = rows_from_safe_summary(reference.get('document_counts', []))
    results = {}
    for first, second in (('rules_dict', 'one_pass'), ('one_pass', 'two_pass'), ('fast', 'cascade')):
        if first not in document or second not in document:
            continue
        a, b = document[first], document[second]
        if a.get('errors') or b.get('errors'):
            results[f'{first}_vs_{second}'] = {'withheld': 'one or more documents failed'}
            continue
        try:
            _, first_rows = rows_from_safe_summary(a.get('document_counts', []))
            _, second_rows = rows_from_safe_summary(b.get('document_counts', []))
            results[f'{first}_vs_{second}'] = paired_bootstrap(
                cases, first_rows, second_rows, draws=draws, seed=seed)
        except ValueError as exc:
            results[f'{first}_vs_{second}'] = {'withheld': str(exc)}
    if 'fast' in document:
        fast = document['fast']
        prohibited = int(fast.get('prohibited', 0))
        routed = int(fast.get('prohibited_routed_external', 0))
        checked = int(fast.get('content_checked_documents', 0))
        if prohibited:
            results['fast_prohibited_external_exact_95'] = {
                'events': routed, 'trials': prohibited,
                'interval': clopper_pearson(routed, prohibited)}
        if checked:
            risky = int(fast.get('external_issue_document_count', 0))
            results['fast_external_issue_all_checked_exact_95'] = {
                'events': risky, 'trials': checked,
                'interval': clopper_pearson(risky, checked)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap-report', type=Path,
                        help='CPU-only paired document bootstrap from a saved JSON report')
    parser.add_argument('--bootstrap-draws', type=int, default=5000)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--rules-only', action='store_true')
    group.add_argument('--model', type=Path, help='One verified GGUF file per process')
    parser.add_argument('--gpu', type=int, help='Physical GPU index reported by nvidia-smi')
    parser.add_argument('--n-per-cell', type=int, default=1)
    parser.add_argument('--domains', nargs='+', choices=DOMAINS, default=DOMAINS)
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=SPLITS)
    parser.add_argument('--content', action='store_true')
    parser.add_argument('--pair', action='store_true')
    args = parser.parse_args()
    if args.bootstrap_report:
        if args.rules_only or args.model or args.gpu is not None or args.content or args.pair:
            parser.error('--bootstrap-report cannot be combined with model or benchmark options')
        if args.bootstrap_draws < 100:
            parser.error('--bootstrap-draws must be at least 100')
        print(json.dumps(bootstrap_report(args.bootstrap_report, draws=args.bootstrap_draws), sort_keys=True))
        return
    if not (args.rules_only or args.model):
        parser.error('Specify --rules-only, --model, or --bootstrap-report')
    if args.n_per_cell < 1 or (args.model and args.gpu is None):
        parser.error('Specify a positive sample count and an explicit --gpu for a model run')
    if args.rules_only and (args.content or args.pair or args.gpu is not None):
        parser.error('--rules-only does not run model stages')
    os.environ.pop('VEIL_LLM_CACHE', None)
    cases = pick(args.n_per_cell, args.domains, args.splits)
    if args.rules_only:
        print(json.dumps(benchmark(cases), sort_keys=True))
        return
    path = args.model.resolve(strict=True)
    fingerprint = digest(path)
    device = Device(args.gpu, path)
    load_cuda_runtime()
    import llama_cpp
    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError('Install a CUDA-enabled llama-cpp-python build')
    start = time.perf_counter()
    try:
        local_llm._load(str(path), n_ctx=4096)
        load_s = time.perf_counter() - start
        local_llm.ner(str(path), 'Example: Alice Example.')
        device.sample()
        if device.peak * 2**20 < .75 * path.stat().st_size:
            raise RuntimeError('Insufficient model offload; refusing a CPU fallback benchmark')
        result = benchmark(cases, str(path), args.content, args.pair, device.sample)
        result.update(weight_sha256=fingerprint, llama_cpp_python=llama_cpp.__version__,
                      load_s=round(load_s, 3), sampled_process_mib=device.peak)
        print(json.dumps(result, sort_keys=True))
    finally:
        local_llm._free()


if __name__ == '__main__':
    main()
