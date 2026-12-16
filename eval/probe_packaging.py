"""Offline factorial probe of benign task packaging on the two development cohorts.

Each document has eight T/D/F conditions and two identical-input controls.
Only decisions, timings, positions and run metadata are exported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import probe_policy as probe  # noqa: E402

bench = probe.bench
llm = probe.local_llm
PROTOCOL = 'fixed-mask-packaging-v1'
FACTORS = ('task', 'delimiters', 'format')
CELLS = tuple(f'{i:03b}' for i in range(8))
CONTROLS = ('000r', '111r')
KEYS = CELLS + CONTROLS
WEIGHTS = {
    '4B': '7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5',
    '8B': 'd98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785',
}


def variants(item):
    """Split the already masked request once. Never splice in a raw task."""
    if not item.body or item.full.count(item.body) != 1:
        raise ValueError('Expected one exact masked body')
    before, after = item.full.split(item.body)
    prefix, suffix = '\n\n---\n', '\n---\n\n'
    if not before.endswith(prefix) or not after.startswith(suffix):
        raise ValueError('Request boundary changed')
    task, fmt = before[:-len(prefix)], after[len(suffix):]
    if not task.strip() or not fmt.strip():
        raise ValueError('Missing task or output instruction')
    result = {}
    for key in CELLS:
        t, d, f = (bit == '1' for bit in key)
        text = ((task + '\n\n' if t else '') + ('---\n' if d else '') + item.body
                + ('\n---' if d else '') + ('\n\n' + fmt if f else ''))
        if len(text) > 1500 or text.count(item.body) != 1:
            raise ValueError('Requires one classifier chunk and one unchanged body')
        result[key] = text
    if result['000'] != item.body or result['111'] != item.full or len(set(result.values())) != 8:
        raise ValueError('Endpoints changed or factorial cells collapsed')
    return result


def schedule(cohort, position):
    """Prespecified document-local shuffle shared by models, independent of labels.

    Control suffixes designate replicates, not later calls. Require at least two
    intervening calls between duplicates, without fixing which runs first.
    """
    for attempt in range(1000):
        prefix = f'{PROTOCOL}:{cohort}:{position}:{attempt}:'
        keys = sorted(KEYS, key=lambda k: hashlib.sha256((prefix + k).encode()).digest())
        if all(abs(keys.index(k) - keys.index(k[:3])) >= 3 for k in CONTROLS):
            return keys
    raise ValueError('No separated control schedule')


def design(remaining=False):
    cases, old_order = probe.cohort(remaining)
    items = probe.prepare(cases)
    source = probe.manifest(cases, items, old_order)
    cohort = 'remaining' if remaining else 'initial'
    views = [variants(item) for item in items]
    orders = [schedule(cohort, i) for i in range(len(cases))]
    meta = {k: v for k, v in source.items() if k.endswith('_sha256') or k == 'sample_count'}
    meta.update(protocol=PROTOCOL, cohort=cohort, keys=list(KEYS), factors=list(FACTORS),
                design_sha256=probe.fingerprint(views), order_sha256=probe.fingerprint(orders),
                runner_sha256=bench.digest(Path(__file__)), calls=len(cases) * len(KEYS))
    return meta, cases, items, views, orders


def run(plan, path, device, directory, model):
    meta, cases, items, views, orders = plan
    records = []
    for i in range(len(cases)):
        local, seconds = {}, {}
        for key in orders[i]:
            # The fast decision-first prompt, schema and decoding are identical
            # for every cell. Only the string in the full-view slot changes.
            item = probe.Input(views[i][key[:3]], items[i].body, items[i].policy)
            try:
                answer, elapsed = probe.classify(path, item, 'full_decision')
                device.sample()
                if type(answer) is not bool or not 0 <= elapsed < float('inf'):
                    raise ValueError('Invalid decision or duration')
            except Exception as exc:
                probe.save(directory, 'stopped', dict(meta, **model, position=i, condition=key,
                           completed_calls=i * len(KEYS) + len(local), error_type=type(exc).__name__))
                raise
            local[key], seconds[key] = answer, round(elapsed, 6)
        records.append(dict(position=i, order=orders[i], local=local, seconds=seconds))
        if len(records) % 10 == 0:
            print('documents completed:', len(records), file=sys.stderr, flush=True)
    probe.save(directory, 'complete', dict(meta, **model, records=records,
               sampled_process_mib=device.peak, errors=0, order_verified=meta['calls']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--check-inputs', action='store_true')
    choice.add_argument('--model', type=Path)
    parser.add_argument('--remaining', action='store_true')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--size', choices=WEIGHTS)
    parser.add_argument('--out', type=Path, help='New private directory, one per model and cohort')
    args = parser.parse_args()
    os.environ.pop('VEIL_LLM_CACHE', None)
    plan = design(args.remaining)
    if args.check_inputs:
        print(json.dumps(plan[0], sort_keys=True))
        return
    if not args.out or not args.size or args.gpu is None or args.gpu < 0:
        parser.error('Specify --size, --gpu and --out for model runs')
    path = args.model.resolve(strict=True)
    if bench.digest(path) != WEIGHTS[args.size]:
        parser.error('Unexpected model weight fingerprint')
    args.out.mkdir(mode=0o700, parents=True)
    device = bench.Device(args.gpu, path)
    bench.load_cuda_runtime()
    import llama_cpp
    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError('GPU offload unavailable')
    model = dict(size=args.size, weight_sha256=WEIGHTS[args.size], llama_cpp_python=llama_cpp.__version__)
    try:
        llm._load(str(path), n_ctx=4096)
        llm.ner(str(path), 'Example: Alice Example.')
        device.sample()
        if device.peak * 2**20 < .75 * path.stat().st_size:
            raise RuntimeError('Insufficient model offload')
        run(plan, str(path), device, args.out, model)
    finally:
        llm._free()


if __name__ == '__main__':
    main()
