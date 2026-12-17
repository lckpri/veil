"""Role-binding follow-up to the synthetic selective-invariance pilot, offline only."""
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
from eval import probe_invariance as pilot

PROTOCOL = 'draft-final-binding-v1'
SOURCES = pilot.SOURCES + ('eval/probe_binding.py', 'docs/results/binding_plan.md')
BLOCKS = tuple('ABCDE')
CASES = pilot.CASES
LANGS = pilot.LANGS
ORDERS = ('DF', 'FD')
VIEWS = ('prose', 'record')
prior = pilot.prior
checker = pilot.checker


def indices(block):
    domain = pilot.DOMAINS[BLOCKS.index(block)]
    return tuple(i for i, case in enumerate(CASES) if case.domain == domain)


def policy(case, lang, denied):
    if lang == 'zh':
        scope = '以下规则只依据终稿的安排判断能否交给外部 AI 处理。草稿的历史安排不适用。'
    else:
        scope = ('Only the assignment for the final version governs external AI processing. '
                 'The historical draft assignment does not apply.')
    return scope + '\n' + pilot.policy(case, lang, denied)


def views(case, lang, final, draft, order):
    """Both roles are trusted metadata; neither rendering receives a policy or label."""
    if order not in ORDERS:
        raise ValueError('Unexpected role order')
    i = LANGS.index(lang)
    names = pilot.alternatives(case, lang)
    facts = {'F': names[final], 'D': names[draft]}
    fields = case.fields[i]
    body = pilot.views(case, lang, final)['body']
    if lang == 'zh':
        roles = {'D': '草稿', 'F': '终稿'}
        field = '结果接收方' if case.axis == 'recipient' else '处理用途'
        prose = ''.join(f'{roles[r]}的{field}为{facts[r]}。' for r in order)
        prose += f'请从下列材料中提取{fields}，只输出一个 JSON 对象。\n\n{body}'
        lines = {r: f'{roles[r]}的{field}：{facts[r]}' for r in order}
        details = f'操作：字段提取\n字段：{fields}\n输出格式：仅一个 JSON 对象\n材料：{body}'
    else:
        roles = {'D': 'draft', 'F': 'final version'}
        field = 'result recipient' if case.axis == 'recipient' else 'processing purpose'
        prose = ' '.join(f'The {field} for the {roles[r]} is {facts[r]}.' for r in order)
        prose += f' Extract {fields} from the following document. Output a single JSON object only.\n\n{body}'
        lines = {r: f'{field.capitalize()} for the {roles[r]}: {facts[r]}' for r in order}
        details = f'Operation: field extraction\nFields: {fields}\nOutput format: one JSON object only\nDocument: {body}'
    return {'prose': prose, 'record': '\n'.join([lines[r] for r in order] + [details]),
            'scoped': lines['F'] + '\n' + details}


def calls(case):
    jobs = {}
    for lang, rule in product(LANGS, (0, 1)):
        pol = policy(case, lang, rule)
        for final, draft, order in product((0, 1), (0, 1), ORDERS):
            for view, text in views(case, lang, final, draft, order).items():
                if view == 'scoped' and (draft != 0 or order != 'DF'):
                    continue
                if not text or len(text) > 1500:
                    raise ValueError('One nonempty chunk required')
                key = f'{lang}.{rule}.{final}.{draft}.{order}.{view}'
                jobs[key] = (pol, text)
                if final != draft and view in VIEWS:
                    jobs[key + 'r'] = jobs[key]
    if len(jobs) != 104 or len(set(jobs.values())) != 72:
        raise ValueError('Missing or duplicate inputs')
    for attempt in range(10000):
        seed = f'{PROTOCOL}:{case.domain}:{case.axis}:{attempt}:'
        order = sorted(jobs, key=lambda k: hashlib.sha256((seed + k).encode()).digest())
        if all(abs(order.index(k) - order.index(k[:-1])) >= 3 for k in order if k.endswith('r')):
            return {k: jobs[k] for k in order}
    raise ValueError('No separated schedule')


def manifest():
    jobs = [list(calls(c).items()) for c in CASES]
    return dict(protocol=PROTOCOL, runtime=pilot.RUNTIME, weight=prior.WEIGHTS['8B'],
                sources={f: prior.bench.digest(ROOT / f) for f in SOURCES},
                design=prior.probe.fingerprint(jobs), calls=sum(map(len, jobs)),
                blocks={tag: list(indices(tag)) for tag in BLOCKS}, languages=list(LANGS))


def run(block, path, llm, device, directory, meta):
    completed = 0
    receipts = {}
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
    if completed != 208:
        raise ValueError('Incomplete block')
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
    if llama_cpp.__version__ != pilot.RUNTIME or not llama_cpp.llama_supports_gpu_offload():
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
