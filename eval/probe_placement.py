"""Offline matched-length format placement experiment on the two development cohorts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import probe_packaging as prior  # noqa: E402

PROTOCOL = 'format-placement-v1'
PLAN = ROOT / 'docs/results/placement_plan.md'
SENTENCES = {
    'cn': ('只输出一个 JSON 对象，不要其他文字。', '请根据这段材料的内容，完成本次所述的任务。'),
    'en': ('Output a single JSON object only.', 'Use the information in this text.'),
}
INLINE = {
    'cn': re.compile(r'并以 *JSON *(?:输出|返回)(?=[:：])|,以JSON返回(?=,)'),
    'en': re.compile(r' as JSON(?=:)'),
}
INSERTIONS = ('PJ', 'PC', 'SJ', 'SC')
CELLS = tuple(i + tag for i in '01' for tag in ('--', *INSERTIONS))
REPEATS = ('1SJr', '1SCr')
KEYS = CELLS + REPEATS


def variants(item, lang, previous):
    """Operate on the known extraction template, not arbitrary user messages."""
    if lang not in INLINE or not item.body or item.full.count(item.body) != 1:
        raise ValueError('Unexpected language or document boundary')
    task, tail = item.full.split(item.body)
    fmt, control = SENTENCES[lang]
    if not task.endswith('\n\n---\n') or tail != '\n---\n\n' + fmt or len(fmt) != len(control):
        raise ValueError('Unexpected template or sentence length')
    task = task[:-6]
    short, removed = INLINE[lang].subn('', task)
    if removed != 1 or not short.strip() or 'JSON' in short:
        raise ValueError('Expected exactly one inline format clause')
    result = {}
    body = '\n\n---\n' + item.body + '\n---'
    for flag, prefix in [('0', short), ('1', task)]:
        result[flag + '--'] = prefix + body
        for kind, sentence in [('J', fmt), ('C', control)]:
            result[flag + 'P' + kind] = prefix + '\n\n' + sentence + body
            result[flag + 'S' + kind] = prefix + body + '\n\n' + sentence
    if (result['1--'] != previous['110'] or result['1SJ'] != previous['111']
            or len(set(result.values())) != len(CELLS)
            or any(v.count(item.body) != 1 or len(v) > 1500 for v in result.values())):
        raise ValueError('Changed anchor, collapsed views or invalid classifier chunk')
    return result


def schedule(cohort, position):
    """Rotate a separated circular permutation once per slot in each 12-row block."""
    n = len(KEYS)
    block, row = divmod(position, n)
    prefix = f'{PROTOCOL}:{cohort}:{block}:'

    def permute(values, tag):
        return sorted(values, key=lambda v: hashlib.sha256(f'{prefix}{tag}:{v}'.encode()).digest())

    shift = permute(range(n), 'rotation')[row]
    for attempt in range(1000):
        keys = permute(KEYS, attempt)
        if all(3 <= abs(keys.index(r) - keys.index(r[:3])) <= n - 3 for r in REPEATS):
            return keys[shift:] + keys[:shift]
    raise ValueError('No balanced schedule')


def design(remaining=False):
    source, cases, items, old_views, _ = prior.design(remaining)
    views = [variants(item, case['lang'], old) for case, item, old in zip(cases, items, old_views)]
    orders = [schedule(source['cohort'], i) for i in range(len(cases))]
    meta = {k: source[k] for k in ('cohort', 'sample_count', 'sample_sha256', 'input_sha256',
                                   'classifier_sha256', 'probe_sha256')}
    meta.update(protocol=PROTOCOL, keys=list(KEYS), calls=len(cases) * len(KEYS),
                plan_sha256=prior.bench.digest(PLAN), previous_runner_sha256=source['runner_sha256'],
                runner_sha256=prior.bench.digest(Path(__file__)),
                design_sha256=prior.probe.fingerprint(views), order_sha256=prior.probe.fingerprint(orders))
    return meta, cases, items, views, orders


def check_lengths(views, tokenizer):
    """Check the full user string fed to _chat, including the no-think suffix."""
    matched = []
    for i, view in enumerate(views):
        for flag in '01':
            texts = [view[flag + name] for name in INSERTIONS]
            lengths = [len(tokenizer(f'<<<\n{text}\n>>>\n/no_think'.encode('utf-8'),
                                     add_bos=False, special=True)) for text in texts]
            if len(set(map(len, texts))) != 1 or len(set(lengths)) != 1 or not lengths[0]:
                raise ValueError(f'Length mismatch at document {i}, inline={flag}: {lengths}')
            matched.append(lengths[0])
    return {'matched_sets': len(matched), 'token_counts_sha256': prior.probe.fingerprint(matched)}


def run(plan, path, device, directory, model):
    """Count only calls that passed both strict parsing and the device guard."""
    meta, cases, items, views, orders = plan
    records = []
    completed = 0
    for i in range(len(cases)):
        local, seconds = {}, {}
        for key in orders[i]:
            text = views[i][key.removesuffix('r')]
            item = prior.probe.Input(text, items[i].body, items[i].policy)
            try:
                answer, elapsed = prior.probe.classify(path, item, 'full_decision')
                device.sample()
                if type(answer) is not bool or not 0 <= elapsed < float('inf'):
                    raise ValueError('Invalid decision or duration')
            except Exception as exc:
                prior.probe.save(directory, 'stopped', dict(
                    meta, **model, position=i, condition=key, completed_calls=completed,
                    error_type=type(exc).__name__))
                raise
            local[key], seconds[key] = answer, round(elapsed, 6)
            completed += 1
        records.append(dict(position=i, order=orders[i], local=local, seconds=seconds))
        if len(records) % 10 == 0:
            print('documents completed:', len(records), file=sys.stderr, flush=True)
    if completed != meta['calls']:
        raise ValueError('Incomplete block')
    prior.probe.save(directory, 'complete', dict(meta, **model, records=records,
                     sampled_process_mib=device.peak, errors=0, order_verified=completed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-inputs', action='store_true')
    mode.add_argument('--model', type=Path)
    parser.add_argument('--remaining', action='store_true')
    parser.add_argument('--size', choices=prior.WEIGHTS)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    os.environ.pop('VEIL_LLM_CACHE', None)
    plan = design(args.remaining)
    if args.check_inputs:
        print(json.dumps(plan[0], sort_keys=True))
        return
    if not args.out or not args.size or args.gpu is None or args.gpu < 0:
        parser.error('Model runs require --out, --size and --gpu')
    path = args.model.resolve(strict=True)
    if prior.bench.digest(path) != prior.WEIGHTS[args.size]:
        parser.error('Weight fingerprint mismatch')
    args.out.mkdir(mode=0o700, parents=True)
    device = prior.bench.Device(args.gpu, path)
    prior.bench.load_cuda_runtime()
    import llama_cpp
    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError('GPU offload unavailable')
    try:
        llm = prior.llm._load(str(path), n_ctx=4096)
        checks = check_lengths(plan[3], llm.tokenize)
        prior.llm.ner(str(path), 'Example: Alice Example.')
        device.sample()
        if device.peak * 2**20 < .75 * path.stat().st_size:
            raise RuntimeError('Insufficient model offload')
        run(plan, str(path), device, args.out, dict(
            size=args.size, weight_sha256=prior.WEIGHTS[args.size],
            llama_cpp_python=llama_cpp.__version__, **checks))
    finally:
        prior.llm._free()


if __name__ == '__main__':
    main()
