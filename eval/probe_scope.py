"""Offline policy-scope crossover with the exact conflicting binding requests."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
from eval import probe_binding as binding

PROTOCOL = 'role-scope-crossover-v1'
SOURCES = binding.SOURCES + ('eval/probe_scope.py', 'docs/results/scope_plan.md')
BLOCKS, CASES, LANGS = binding.BLOCKS, binding.CASES, binding.LANGS
ORDERS, VIEWS = binding.ORDERS, binding.VIEWS
indices = binding.indices
prior, checker = binding.prior, binding.checker
ROLES = ('D', 'F')


def policy(case, lang, denied, scope, mentions):
    """Change applicability without changing the request or the value clauses."""
    if scope not in ROLES or mentions not in ORDERS:
        raise ValueError('Expected a governed role and a policy order')
    if lang == 'zh':
        roles = {'D': '草稿', 'F': '终稿'}
        lines = [f'{roles[r]}的安排' + ('适用以下规则。' if r == scope else '不适用以下规则。')
                 for r in mentions]
    else:
        roles = {'D': 'draft', 'F': 'final version'}
        lines = [f'The assignment for the {roles[r]} ' +
                 ('is governed by the rules below.' if r == scope else 'is not governed by the rules below.')
                 for r in mentions]
    return '\n'.join(lines + [binding.pilot.policy(case, lang, denied)])


def calls(case):
    jobs = {}
    for lang, rule, final, scope, mentions, order in product(LANGS, (0, 1), (0, 1), ROLES, ORDERS, ORDERS):
        pol = policy(case, lang, rule, scope, mentions)
        texts = binding.views(case, lang, final, 1 - final, order)
        for view in VIEWS:
            key = f'{lang}.{rule}.{final}.{scope}.{mentions}.{order}.{view}'
            jobs[key] = (pol, texts[view])
    if (len(jobs) != 128 or len(set(jobs.values())) != 128
            or any(not text or len(text) > 1500 for _, text in jobs.values())):
        raise ValueError('Invalid crossover or multiple checker chunks')
    seed = f'{PROTOCOL}:{case.domain}:{case.axis}:'
    return dict(sorted(jobs.items(), key=lambda row: hashlib.sha256((seed + row[0]).encode()).digest()))


def manifest():
    jobs = [list(calls(c).items()) for c in CASES]
    return dict(protocol=PROTOCOL, runtime=binding.pilot.RUNTIME, weight=prior.WEIGHTS['8B'],
                sources={f: prior.bench.digest(ROOT / f) for f in SOURCES},
                design=prior.probe.fingerprint(jobs), calls=sum(map(len, jobs)),
                blocks={tag: list(indices(tag)) for tag in BLOCKS}, languages=list(LANGS))


def run(block, path, llm, device, directory, meta):
    completed, receipts = 0, {}
    for index in indices(block):
        records = []
        for key, (pol, text) in calls(CASES[index]).items():
            try:
                wrapped = f'<<<\n{text}\n>>>\n/no_think'.encode('utf-8')
                tokens = len(llm.tokenize(wrapped, add_bos=False, special=True))
                item = prior.probe.Input(text, text, pol)
                start = time.perf_counter()
                outcome = checker.check(path, item)
                elapsed = time.perf_counter() - start
                device.sample()
                if not isinstance(outcome, checker.Outcome) or not 0 <= elapsed < math.inf or not 0 < tokens <= 4096:
                    raise ValueError('Invalid measurement')
            except Exception as exc:
                prior.probe.save(directory, 'stopped', dict(block=block, completed=completed,
                                 scenario=index, key=key, error_type=type(exc).__name__))
                raise
            records.append([key, outcome.value, tokens, round(elapsed * 1000, 3)])
            completed += 1
        prior.probe.save(directory, f'case-{index}', dict(index=index, records=records))
        receipts[str(index)] = prior.bench.digest(directory / f'case-{index}.json')
    if completed != 256:
        raise ValueError('Incomplete crossover')
    prior.probe.save(directory, 'complete', dict(block=block, registration=prior.probe.fingerprint(meta),
                     calls=completed, receipts=receipts, sampled_process_mib=device.peak))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block', choices=BLOCKS)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--registration')
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    meta = manifest()
    if args.check_inputs:
        print(json.dumps(meta, sort_keys=True))
        return
    if (not args.block or not args.model or args.gpu is None or args.gpu < 0 or not args.out
            or args.registration != prior.probe.fingerprint(meta)):
        parser.error('Expected block, model, GPU, fresh output and frozen registration')
    path = args.model.resolve(strict=True)
    if prior.bench.digest(path) != meta['weight']:
        raise ValueError('Wrong model')
    os.environ.pop('VEIL_LLM_CACHE', None)
    args.out.mkdir(mode=0o700, parents=True)
    device = prior.bench.Device(args.gpu, path)
    prior.bench.load_cuda_runtime()
    import llama_cpp
    if llama_cpp.__version__ != meta['runtime'] or not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError('Unexpected runtime or unavailable offload')
    try:
        llm = prior.llm._load(str(path), n_ctx=4096)
        prior.llm.ner(str(path), 'Example: Alice Example.')
        device.sample()
        if device.peak * 2**20 < .75 * path.stat().st_size:
            raise RuntimeError('Insufficient offload')
        run(args.block, str(path), llm, device, args.out, meta)
    finally:
        prior.llm._free()


if __name__ == '__main__':
    main()
