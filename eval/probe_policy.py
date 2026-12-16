"""Offline 2 x 2 diagnostic of the local content classifier on fixed masked inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import bench_gpu as bench  # noqa: E402
from veil import local_llm  # noqa: E402

# Both the example and the grammar request the same field order. No changes to the gateway.
ORDERS = {'decision': ('violates', 'category', 'reason'), 'reason': ('reason', 'category', 'violates')}
CONDITIONS = ('full_decision', 'body_decision', 'body_reason', 'full_reason')


@dataclass(frozen=True)
class Input:
    full: str
    body: str
    policy: str


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def cohort(remaining=False):
    initial = bench.pick()
    if not remaining:
        return initial, CONDITIONS
    used = {case['id'] for case in initial}
    rest = [case for case in bench.pick(sys.maxsize) if case['id'] not in used]
    if {case['text'] for case in rest} & {case['text'] for case in initial}:
        raise ValueError('Shared document across development cohorts')
    return rest, tuple(reversed(CONDITIONS))


def prepare(cases):
    mask_types = yaml.safe_load((ROOT / 'policy.yaml').read_text(encoding='utf-8'))['mask_types']
    policies = yaml.safe_load((ROOT / 'eval/domains.yaml').read_text(encoding='utf-8'))
    inputs = []
    for c in cases:
        pipe = bench.pipeline(c, mask_types, policies)  # rules + synthetic directory, no model
        masked, vault, decision = pipe.prepare(bench.build_request(c, 'offline'), bench.OpenAIFormat)
        if decision.action != 'api' or decision.content_check is not None:
            raise ValueError('Unexpected route during fixed masking')
        # The gateway checks the user message before inserting its system note.
        full = masked['messages'][-1]['content']
        body = pipe.masker.apply(c['text'], vault)
        if not body or full.count(body) != 1 or len(full) > 1500:
            raise ValueError('Probe requires a unique, unchanged body and one classifier chunk')
        inputs.append(Input(full, body, policies[c['domain']]['policy'].strip()))
    return inputs


def specification(order):
    keys = ORDERS[order]
    fields = local_llm._CLS_SCHEMA['properties']
    schema = dict(local_llm._CLS_SCHEMA, required=list(keys), properties={k: fields[k] for k in keys})
    example = {'violates': 'true|false', 'category': '"..."', 'reason': '"one short sentence"'}

    def render(names):
        return 'Output JSON: {' + ', '.join(f'"{k}": {example[k]}' for k in names) + '}'

    original = render(ORDERS['decision'])
    if local_llm.CLS_SYSTEM.count(original) != 1:
        raise ValueError('Classifier template changed; update the probe explicitly')
    return local_llm.CLS_SYSTEM.replace(original, render(keys)), schema


def classify(path, item, condition):
    view, order = condition.split('_')
    system, schema = specification(order)
    text = getattr(item, view)
    start = time.perf_counter()
    raw = local_llm._chat(path, system + item.policy, f'<<<\n{text}\n>>>',
                          max_tokens=200, schema=schema)
    elapsed = time.perf_counter() - start
    try:
        pairs = json.loads(raw, object_pairs_hook=lambda parts: parts)
        if not raw.lstrip().startswith('{') or tuple(k for k, _ in pairs) != ORDERS[order]:
            raise ValueError('key order mismatch')
        answer = dict(pairs)
        if type(answer['violates']) is not bool or not all(isinstance(answer[k], str) for k in ('reason', 'category')):
            raise ValueError('schema mismatch')
    except (TypeError, ValueError, KeyError):
        # Never emit the response or turn a parsing failure into a negative decision.
        raise RuntimeError('Unusable classifier reply or unexpected key order') from None
    return answer['violates'], elapsed


def summarize(cases, answers):
    if len(cases) != len(answers) or not cases:
        raise ValueError('Incomplete condition')
    gold = [c['violates'] for c in cases]
    predicted = [a for a, _ in answers]
    if any(type(x) is not bool for x in gold + predicted):
        raise ValueError('Non-boolean decision')
    return {
        'attempts': len(gold), 'errors': 0, 'order_verified': len(gold),
        'prohibited': sum(gold), 'allowed': len(gold) - sum(gold),
        'prohibited_kept_local': sum(y and a for y, a in zip(gold, predicted)),
        'prohibited_routed_external': sum(y and not a for y, a in zip(gold, predicted)),
        'allowed_kept_local': sum(not y and a for y, a in zip(gold, predicted)),
        'allowed_routed_external': sum(not y and not a for y, a in zip(gold, predicted)),
        'latency': bench.timing([s * 1000 for _, s in answers]),
        'local': predicted,
    }


def manifest(cases, inputs, conditions=CONDITIONS):
    return {'protocol': 'fixed-mask-2x2-v1', 'sample_count': len(cases),
            'sample_sha256': fingerprint(cases), 'input_sha256': fingerprint([vars(x) for x in inputs]),
            'probe_sha256': bench.digest(Path(__file__)),
            'classifier_sha256': bench.digest(Path(local_llm.__file__)),
            'conditions': list(conditions)}


def save(directory, name, record):
    # One private output directory per invocation. An interrupted condition has no final file.
    temp = directory / (name + '.part')
    with temp.open('x', encoding='utf-8') as f:
        json.dump(record, f, sort_keys=True, allow_nan=False)
    temp.rename(directory / (name + '.json'))


def run(cases, inputs, path, device, directory, meta):
    for condition in meta.get('conditions', CONDITIONS):
        answers = []
        for index, item in enumerate(inputs):
            try:
                answers.append(classify(path, item, condition))
                device.sample()
            except Exception as exc:
                save(directory, 'stopped', dict(meta, condition=condition, completed=index,
                                                 error_type=type(exc).__name__))
                raise
        metrics = summarize(cases, answers)
        save(directory, condition, dict(meta, condition=condition, metrics=metrics,
                                        sampled_process_mib=device.peak))
        print(condition, 'n=', len(answers), 'missed=', metrics['prohibited_routed_external'],
              'overrouted=', metrics['allowed_kept_local'], flush=True, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--check-inputs', action='store_true')
    choice.add_argument('--model', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--out', type=Path, help='New directory for validated condition files')
    parser.add_argument('--remaining', action='store_true',
                        help='Use the other development documents, reversing condition order')
    args = parser.parse_args()
    os.environ.pop('VEIL_LLM_CACHE', None)
    cases, conditions = cohort(args.remaining)
    inputs = prepare(cases)
    meta = manifest(cases, inputs, conditions)
    if args.check_inputs:
        print(json.dumps(meta, sort_keys=True))
        return
    if args.gpu is None or args.gpu < 0 or not args.sha256 or not args.out:
        parser.error('model runs require --sha256, --gpu and --out')
    path = args.model.resolve(strict=True)
    if bench.digest(path) != args.sha256:
        parser.error('weight SHA-256 mismatch')
    args.out.mkdir(mode=0o700, parents=True)
    device = bench.Device(args.gpu, path)
    bench.load_cuda_runtime()
    import llama_cpp
    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError('GPU offload unavailable')
    meta.update(weight_sha256=args.sha256, llama_cpp_python=llama_cpp.__version__)
    try:
        local_llm._load(str(path), n_ctx=4096)
        local_llm.ner(str(path), 'Example: Alice Example.')
        device.sample()
        if device.peak * 2**20 < .75 * path.stat().st_size:
            raise RuntimeError('Insufficient model offload')
        run(cases, inputs, str(path), device, args.out, meta)
        print(json.dumps(dict(meta, completed=len(CONDITIONS)), sort_keys=True))
    finally:
        local_llm._free()


if __name__ == '__main__':
    main()
