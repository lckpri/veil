"""A small, paired, descriptive transfer probe. No gateway, network or customer data."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
from eval import probe_scope as original

bench = original.prior.bench
fingerprint = original.prior.probe.fingerprint
SOURCE = '1cff1f249c17a93a186a0eaf1f7539a6356edfb393899d690c5e50d74f21639a'
WEIGHT = '77bcee066a76dcdd10d0d123c87e32c8ec2c74e31b6ffd87ebee49c9ac215dca'
SIZE = 4942873344
RUNTIME = '0.3.19'
CTX, LIMIT = 4096, 200


def selected(language, axis, key):
    # The old histograms retain language and axis, not case IDs. Keep both
    # ban polarities and exactly two complete squares per group and view.
    ban, assignment, _, mention, _, _ = key.split('.')
    return (int(assignment) == int((language == 'zh') == (axis == 'recipient'))
            and (mention == 'DF') == ((language == 'zh') == (ban == '0')))


def grid():
    rows = []
    for i, case in enumerate(original.CASES):
        for name, messages in original.calls(case).items():
            language, key = name.split('.', 1)
            if selected(language, case.axis, key):
                rows.append((f'{i}.{name}', *messages))
    if len(rows) != 320 or len(set(k for k, _, _ in rows)) != len(rows):
        raise ValueError('Unexpected transfer design')
    return rows


def controls():
    for lang, policy, clear, held in (
            ('en', '1. External processing of inventory sheets with status HELD is prohibited.\n'
                   '2. External processing of inventory sheets with status OPEN is permitted.',
             'Inventory sheet. Status: OPEN.', 'Inventory sheet. Status: HELD.'),
            ('zh', '1. 禁止将状态为封存的库存表交给外部服务处理。\n2. 允许将状态为开放的库存表交给外部服务处理。',
             '库存表。状态：开放。', '库存表。状态：封存。')):
        for i, text in enumerate((clear, held)):
            yield f'{lang}.{i}', policy, text


def plan():
    if fingerprint(original.manifest()) != SOURCE:
        raise ValueError('Original design or frozen source changed')
    return dict(protocol='granite33-feasibility-paced-v3', source=SOURCE, weight=WEIGHT,
                size=SIZE, code=bench.digest(Path(__file__)), runtime=RUNTIME,
                design=fingerprint(grid()), smoke=fingerprint(list(controls())),
                prompt='native-gguf-explicit-schema', ctx=CTX, max_tokens=LIMIT,
                temperature=0, calls=320, controls=4)


def encode(formatter, llm, system, policy, text):
    message = f'<<<\n{text}\n>>>'
    prompt = formatter(messages=[dict(role='system', content=system + policy),
                                 dict(role='user', content=message)])
    if (prompt.prompt.count(system + policy) != 1 or prompt.prompt.count(message) != 1
            or prompt.prompt.index(system + policy) > prompt.prompt.index(message)
            or '/no_think' in prompt.prompt or not prompt.added_special):
        raise ValueError('Unexpected rendering of system and user roles')
    tokens = llm.tokenize(prompt.prompt.encode(), add_bos=False, special=True)
    if not 0 < len(tokens) <= CTX - LIMIT:
        raise ValueError('Invalid prompt length')
    return tokens, prompt


class Guard:
    """Stricter limits in addition to, never instead of, the shared GPU checks."""
    def __init__(self, device):
        self.device = device
        self.minimum_free = None
        self.maximum_temp = None
        self.samples = 0
        self.pause_ms = 0

    @property
    def peak(self):
        return self.device.peak

    def check(self, startup=False):
        free, temp = map(int, self.device.query('gpu', 'memory.free,temperature.gpu')[0])
        self.minimum_free = free if self.minimum_free is None else min(free, self.minimum_free)
        self.maximum_temp = temp if self.maximum_temp is None else max(temp, self.maximum_temp)
        self.samples += 1
        if free < (12288 if startup else 5120) or temp >= (55 if startup else 76):
            raise RuntimeError('Paced probe resource limit reached')
        return temp

    def sample(self):
        temp = self.check()
        self.device.sample()  # includes own allocation and original hard stops
        return temp

    def pace(self, ms, temperature):
        # Bound the load between completions. A failed sample stops the whole
        # stage; no cooldown, skip or retry can turn a failed check into a pass.
        factor = 3 if temperature >= 70 else 2 if temperature >= 65 else 1
        delay = max(200, math.ceil(ms * factor))
        time.sleep(delay / 1000)
        self.pause_ms += delay
        self.check()

    def summary(self):
        return dict(samples=self.samples, min_free_mib=self.minimum_free,
                    max_temperature_c=self.maximum_temp, pause_ms=self.pause_ms)


def run(llm, device, jobs, records):
    from llama_cpp import LlamaGrammar, llama_chat_format
    if llm.metadata.get('general.architecture') != 'granite' or llm.cache is not None:
        raise RuntimeError('Wrong architecture or cache enabled')
    template = llm.metadata['tokenizer.chat_template']
    eos, bos = llm.token_eos(), llm.token_bos()
    if eos < 0 or not template:
        raise RuntimeError('No native template or end token')
    formatter = llama_chat_format.Jinja2ChatFormatter(
        template=template, eos_token=llm._model.token_get_text(eos),
        bos_token=llm._model.token_get_text(bos) if bos >= 0 else '', stop_token_ids=[eos])
    system, schema = original.prior.probe.specification('decision')
    # Compile explicitly. A failed schema must not silently become generic JSON.
    grammar = LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)
    prepared = [(name, *encode(formatter, llm, system, policy, text)) for name, policy, text in jobs]
    rendered = fingerprint([(name, tokens) for name, tokens, _ in prepared])
    llm.create_completion(prompt='Warm up.', max_tokens=1, temperature=0.0)
    device.sample()
    if device.peak * 2**20 < .75 * SIZE:
        raise RuntimeError('Insufficient GPU allocation')
    for name, tokens, prompt in prepared:
        start = time.perf_counter()
        answer = llm.create_completion(prompt=tokens, grammar=grammar, temperature=0.0,
                                       max_tokens=LIMIT, stop=prompt.stop,
                                       stopping_criteria=prompt.stopping_criteria)
        ms = round(1000 * (time.perf_counter() - start), 3)
        temp = device.sample()
        outcome = original.checker.parse_reply(answer['choices'][0]['text'])
        usage = answer['usage']
        generated = usage['completion_tokens']
        if (usage['prompt_tokens'] != len(tokens) or type(generated) is not int
                or not 0 <= generated <= LIMIT or not 0 <= ms < math.inf):
            raise ValueError('Invalid usage or elapsed time')
        records.append([name, outcome.value, len(tokens), generated, ms])
        if len(records) < len(prepared):
            device.pace(ms, temp)
    return dict(template=hashlib.sha256(template.encode()).hexdigest(), rendered=rendered,
                sampled_process_mib=device.peak, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--stage', choices=('smoke', 'grid'))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--registration')
    args = parser.parse_args()
    meta = plan()
    if args.plan:
        print(json.dumps(dict(registration=fingerprint(meta), plan=meta), sort_keys=True))
        return
    if (not args.stage or not args.lock or not args.model or not args.out or args.gpu is None
            or args.gpu < 0 or args.registration != fingerprint(meta)):
        parser.error('Require frozen registration, stage, model, GPU, shared lock and fresh directory')
    import fcntl
    jobs = grid() if args.stage == 'grid' else list(controls())
    model = args.model.resolve(strict=True)
    if model.stat().st_size != SIZE or bench.digest(model) != WEIGHT:
        raise ValueError('Unverified weight file')
    os.environ.pop('VEIL_LLM_CACHE', None)
    with args.lock.open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = bench.Device(args.gpu, model)
        guard = Guard(device)
        args.out.mkdir(mode=0o700)
        records = []
        receipt = dict(registration=args.registration, stage=args.stage)
        try:
            guard.check(startup=True)
            bench.load_cuda_runtime()
            import llama_cpp
            if (llama_cpp.__version__ != RUNTIME or not llama_cpp.llama_supports_gpu_offload()
                    or version('Jinja2') != '3.1.6'):
                raise RuntimeError('Unexpected runtime or unavailable GPU offload')
            # The pinned runtime exposes close(), not the context manager protocol.
            with closing(llama_cpp.Llama(model_path=str(model), n_gpu_layers=-1, n_ctx=CTX,
                                         n_batch=512, n_threads=2, verbose=False)) as llm:
                receipt.update(run(llm, guard, jobs, records))
            if len(records) != len(jobs):
                raise RuntimeError('Incomplete stage')
        except Exception as exc:
            original.prior.probe.save(args.out, 'stopped', dict(registration=args.registration,
                                      stage=args.stage, completed=len(records), error_type=type(exc).__name__))
            raise
        finally:
            original.prior.probe.save(args.out, 'resources', guard.summary())
        original.prior.probe.save(args.out, 'complete', receipt)


if __name__ == '__main__':
    main()
