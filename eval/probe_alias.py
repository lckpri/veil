"""Matched role names and exemption wording on the existing synthetic panel."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
from eval import probe_transfer as base

PROTOCOL = 'role-alias-exemption-v1'
PRIOR = '07103041dfac795e09328b18cfec20434f2bf30ad05cb03d6e4bd1e460fec3ba'
SOURCES = base.original.SOURCES + ('eval/probe_transfer.py', 'eval/probe_alias.py',
                                   'docs/results/alias_plan.md')
MODELS = {'qwen': base.original.prior.WEIGHTS['8B'], 'granite': base.WEIGHT}
NAMES = {'en': (('draft', 'final version'), ('blue version', 'green version')),
         'zh': (('草稿', '终稿'), ('蓝版', '绿版'))}
EXEMPT = {'en': ('is not governed by the rules below.', 'is exempt from the rules below.'),
          'zh': ('不适用以下规则。', '免受以下规则约束。')}
LABELS = ('original', 'blue', 'green')
WORDING = ('negative', 'exempt')
BAN_ONE = (0, 1, 2, 8, 9)


def render(lang, policy, message, labels, wording):
    if labels not in LABELS or wording not in WORDING:
        raise ValueError('Unknown rendering')
    original, colors = NAMES[lang]
    new = {'original': original, 'blue': colors, 'green': colors[::-1]}[labels]

    def rename(text):
        if any(text.count(role) != 1 for role in original) or any(color in text for color in colors):
            raise ValueError('Expected two unambiguous roles')
        return re.sub('|'.join(map(re.escape, original)),
                      lambda m: new[original.index(m[0])], text)

    preamble, clauses = policy.split('\n')[:2], policy.split('\n')[2:]
    if len(clauses) != 2:
        raise ValueError('Unexpected value rules')
    preamble = rename('\n'.join(preamble))
    neg, replacement = EXEMPT[lang]
    if preamble.count(neg) != 1:
        raise ValueError('Expected one non-governing clause')
    if wording == 'exempt':
        preamble = preamble.replace(neg, replacement)
    return '\n'.join([preamble, *clauses]), rename(message)


def jobs():
    rows = []
    for key, policy, message in base.grid():
        index, lang, ban, final, scope, mention, order, view = key.split('.')
        if view != 'record' or int(ban) != int(int(index) in BAN_ONE):
            continue
        for labels in LABELS:
            for wording in WORDING:
                name = '.'.join((index, lang, scope, order, labels, wording))
                pol, msg = render(lang, policy, message, labels, wording)
                rows.append((name, pol, msg))
    if (len(rows) != 480 or len({k for k, _, _ in rows}) != 480
            or len({(p, m) for _, p, m in rows}) != 480):
        raise ValueError('Unbalanced or repeated inputs')
    return sorted(rows, key=lambda x: sha256((PROTOCOL + ':' + x[0]).encode()).digest())


def plan():
    if base.fingerprint(base.plan()) != PRIOR:
        raise ValueError('Wrong parent design')
    return dict(protocol=PROTOCOL, parent=PRIOR, weights=MODELS, runtime=base.RUNTIME,
                design=base.fingerprint(jobs()), calls_per_model=480, controls_per_model=4,
                sources={f: base.bench.digest(ROOT / f) for f in SOURCES})


def run_qwen(llm, guard, queue, records):
    if llm.cache is not None or llm.metadata.get('general.architecture') != 'qwen3':
        raise RuntimeError('Unexpected model or response cache')
    system, schema = base.original.prior.probe.specification('decision')
    template = llm.metadata['tokenizer.chat_template']
    if not template or llm.chat_format == 'llama-2':
        raise RuntimeError('Missing chat template or fallback')
    llm.create_completion(prompt='Warm up.', max_tokens=1, temperature=0.0)
    guard.sample()
    if guard.peak * 2**20 < .75 * 5027783488:
        raise RuntimeError('Insufficient GPU allocation')
    for key, policy, text in queue:
        messages = [dict(role='system', content=system + policy),
                    dict(role='user', content=f'<<<\n{text}\n>>>\n/no_think')]
        start = time.perf_counter()
        result = llm.create_chat_completion(messages=messages, temperature=0.0,
                    max_tokens=base.LIMIT, response_format={'type': 'json_object', 'schema': schema})
        ms = round(1000 * (time.perf_counter() - start), 3)
        temp = guard.sample()
        raw = result['choices'][0]['message']['content'] or ''
        reply = base.original.checker.parse_reply(re.sub(r'<think>.*?</think>', '', raw, flags=re.S).strip())
        usage = result['usage']
        n, m = usage['prompt_tokens'], usage['completion_tokens']
        if (type(n) is not int or not 0 < n <= base.CTX - base.LIMIT or type(m) is not int
                or not 0 <= m <= base.LIMIT or not 0 <= ms < math.inf):
            raise ValueError('Invalid token or timing record')
        records.append([key, reply.value, n, m, ms])
        if len(records) < len(queue):
            guard.pace(ms, temp)
    return dict(template=sha256(template.encode()).hexdigest(), sampled_process_mib=guard.peak,
                records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--registration')
    parser.add_argument('--config', choices=tuple(MODELS))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    registration = base.fingerprint(plan())
    if args.plan:
        print(json.dumps(dict(plan=plan(), registration=registration), sort_keys=True))
        return
    if (args.registration != registration or not args.config or args.gpu is None or args.gpu < 0
            or not args.lock or not args.model or not args.out):
        parser.error('Require registration, configuration, model, shared lock, GPU and new directory')
    import fcntl
    path = args.model.resolve(strict=True)
    if base.bench.digest(path) != MODELS[args.config]:
        raise ValueError('Unverified model file')
    os.environ.pop('VEIL_LLM_CACHE', None)
    with args.lock.open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard = base.Guard(base.bench.Device(args.gpu, path))
        args.out.mkdir(mode=0o700)
        receipt = dict(registration=registration, config=args.config)
        records, control = [], []
        stage = 'startup'
        try:
            guard.check(startup=True)
            base.bench.load_cuda_runtime()
            import llama_cpp
            if (llama_cpp.__version__ != base.RUNTIME or version('Jinja2') != '3.1.6'
                    or not llama_cpp.llama_supports_gpu_offload()):
                raise RuntimeError('Unexpected runtime or missing GPU support')
            infer = run_qwen if args.config == 'qwen' else base.run
            with closing(llama_cpp.Llama(model_path=str(path), n_gpu_layers=-1, n_ctx=base.CTX,
                                         n_batch=512, n_threads=2, verbose=False)) as llm:
                stage = 'controls'
                smoke = infer(llm, guard, list(base.controls()), control)
                if len(control) != 4 or any(v[1] not in ('local', 'external') for v in control):
                    raise RuntimeError('Unusable smoke control')
                guard.pace(control[-1][-1], guard.sample())
                stage = 'grid'
                result = infer(llm, guard, jobs(), records)
                if result['template'] != smoke['template'] or len(records) != 480:
                    raise RuntimeError('Incomplete or inconsistent stage')
            receipt.update(template=result['template'], sampled_process_mib=guard.peak,
                           controls=control, records=records, resources=guard.summary())
        except Exception as exc:
            base.original.prior.probe.save(args.out, 'stopped', dict(receipt, stage=stage,
                       controls=len(control), completed=len(records), error_type=type(exc).__name__,
                       resources=guard.summary()))
            raise
        base.original.prior.probe.save(args.out, 'complete', receipt)


if __name__ == '__main__':
    main()
