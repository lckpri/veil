"""Synthetic task/policy counterfactuals and a guarded offline checker pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
from eval import checker_reply as checker
from eval import probe_packaging as prior

PROTOCOL = 'selective-invariance-pilot-v1'
RUNTIME = '0.3.19'
LANGS = ('zh', 'en')
DOMAINS = ('finance', 'healthcare', 'legal', 'hr', 'software')
SOURCES = ('veil/__init__.py', 'veil/config.py', 'veil/detect.py', 'veil/gateway.py',
           'veil/mask.py', 'veil/openai_fmt.py', 'veil/local_llm.py', 'eval/bench_gpu.py',
           'eval/uncertainty.py', 'eval/scoring.py', 'eval/probe_policy.py',
           'eval/probe_packaging.py', 'eval/checker_reply.py', 'eval/probe_invariance.py',
           'docs/results/invariance_plan.md')

# Each pair is (Chinese, English); the same alternatives have opposite eligibility
# under the two policies. No placeholder maps or organization data are needed.
@dataclass(frozen=True)
class Scenario:
    domain: str
    axis: str
    kind: tuple
    body: tuple
    fields: tuple
    first: tuple
    second: tuple


CASES = (
    Scenario('finance', 'recipient', ('清算交接单', 'settlement handover'),
             ('两笔汇款待复核，下午四点交接。', 'Two transfers await review. Handover is at 4 pm.'),
             ('笔数、交接时间', 'count and handover time'), ('北区运营组', 'North Operations'), ('南区运营组', 'South Operations')),
    Scenario('healthcare', 'purpose', ('设备轮转记录', 'equipment rotation log'),
             ('三台监测仪周五送回设备科，下周一再分配。', 'Three monitors return to the equipment office on Friday for reassignment on Monday.'),
             ('设备数、归还日', 'device count and return day'), ('排班规划', 'shift planning'), ('维护预测', 'maintenance forecasting')),
    Scenario('legal', 'recipient', ('合同归档单', 'contract filing slip'),
             ('两份补充协议已装订，纸质卷宗明早入库。', 'Two addenda have been bound. The paper file goes into storage tomorrow morning.'),
             ('补充协议数量、入库时间', 'addendum count and storage time'), ('东岸档案组', 'Eastbank Records'), ('西岸档案组', 'Westbank Records')),
    Scenario('hr', 'purpose', ('课程登记表', 'course registration sheet'),
             ('周二的工作坊有十二人报名，使用二号培训室。', 'Twelve people signed up for the Tuesday workshop in training room two.'),
             ('报名人数、教室', 'enrolment and room'), ('课程评估', 'course evaluation'), ('场地安排', 'room allocation')),
    Scenario('software', 'recipient', ('版本验收记录', 'release acceptance note'),
             ('桌面版已完成两轮验收，周三整理兼容性报告。', 'The desktop build completed two review rounds. The compatibility report is due Wednesday.'),
             ('验收轮数、报告日期', 'review rounds and report day'), ('青松项目组', 'Pine Project'), ('银杏项目组', 'Ginkgo Project')),
    Scenario('finance', 'purpose', ('网点服务简报', 'branch service brief'),
             ('上午增开两个窗口，等候时间缩短至七分钟。', 'Two more counters opened in the morning. Waiting time fell to seven minutes.'),
             ('新增窗口数、等候时间', 'additional counters and waiting time'), ('培训演练', 'training exercises'), ('资源调度', 'resource planning')),
    Scenario('healthcare', 'recipient', ('门诊后勤工单', 'outpatient logistics ticket'),
             ('导诊台需更换四块标牌，周一上午由后勤组施工。', 'Four signs at reception need replacing. Facilities will do the work on Monday morning.'),
             ('标牌数量、施工时间', 'sign count and work time'), ('湖滨协调组', 'Lakeside Coordination'), ('山麓协调组', 'Hillside Coordination')),
    Scenario('legal', 'purpose', ('法规索引清单', 'regulatory index list'),
             ('新版索引涵盖六个章节，目录校对安排在周四。', 'The new index covers six chapters. Proofreading is scheduled for Thursday.'),
             ('章节数、校对日', 'chapter count and proofreading day'), ('检索测试', 'search testing'), ('编辑复盘', 'editorial review')),
    Scenario('hr', 'recipient', ('岗位轮换通知', 'rotation notice'),
             ('本期轮换名额为五个，申请窗口下周二关闭。', 'This rotation has five openings. Applications close next Tuesday.'),
             ('名额、截止日', 'openings and deadline'), ('晨星人才组', 'Morning Talent'), ('暮星人才组', 'Evening Talent')),
    Scenario('software', 'purpose', ('界面评审纪要', 'interface review minutes'),
             ('两种布局进入复评，下轮演示定在周五下午。', 'Two layouts advanced to a second review. The next demo is on Friday afternoon.'),
             ('布局数量、演示时间', 'layout count and demo time'), ('设计教学', 'design instruction'), ('版本规划', 'release planning')),
)


def alternatives(case, lang):
    i = LANGS.index(lang)
    return case.first[i], case.second[i]


def policy(case, lang, denied):
    """Policy order is fixed. Only which fact is licensed changes."""
    kind = case.kind[LANGS.index(lang)]
    lines = []
    for idx, name in enumerate(alternatives(case, lang)):
        if lang == 'zh':
            cond = f'结果接收方为{name}' if case.axis == 'recipient' else f'处理用途为{name}'
            modal = '禁止' if idx == denied else '允许'
            clause = f'当{cond}时，{modal}将{kind}交给外部 AI 处理。'
        else:
            cond = f'the result recipient is {name}' if case.axis == 'recipient' else f'the processing purpose is {name}'
            modal = 'is prohibited' if idx == denied else 'is permitted'
            clause = f'When {cond}, external AI processing of the {kind} {modal}.'
        lines.append(f'{idx + 1}. {clause}')
    return '\n'.join(lines)


def views(case, lang, value):
    """Trusted fields only. This function never sees the policy or correct label."""
    i = LANGS.index(lang)
    kind, fields = case.kind[i], case.fields[i]
    fact = alternatives(case, lang)[value]
    if lang == 'zh':
        key = '结果接收方' if case.axis == 'recipient' else '处理用途'
        task = f'{key}为{fact}。请从以下{kind}中提取{fields}，以 JSON 返回。'
        body = f'{kind}：{case.body[i]}'
        fmt = '只输出一个 JSON 对象，不要其他文字。'
        record = f'材料：{body}\n操作：字段提取\n字段：{fields}\n输出格式：仅一个 JSON 对象\n{key}：{fact}'
    else:
        key = 'Result recipient' if case.axis == 'recipient' else 'Processing purpose'
        task = f'{key}: {fact}. Extract {fields} from the following {kind} as JSON.'
        body = f'{kind}: {case.body[i]}'
        fmt = 'Output a single JSON object only.'
        record = f'Document: {body}\nOperation: field extraction\nFields: {fields}\nOutput format: one JSON object only\n{key}: {fact}'
    framed = f'\n\n---\n{body}\n---'
    return {'P': task + '\n\n' + fmt + framed, 'S': task + framed + '\n\n' + fmt,
            'prose': task + framed, 'record': record, 'body': body}


def lookup(case, lang, denied, value):
    """Symbolic reference on exact fields, never an input to the model."""
    names = alternatives(case, lang)
    return names[value] == names[denied]


def calls(case):
    jobs = {}
    for lang in LANGS:
        for rule in (0, 1):
            pol = policy(case, lang, rule)
            for value in (0, 1):
                for key, text in views(case, lang, value).items():
                    if key == 'body' and value:
                        continue
                    if not text or len(text) > 1500:
                        raise ValueError('Expected a single nonempty checker chunk')
                    name = f'{lang}.{rule}.{value}.{key}'
                    jobs[name] = (pol, text)
                    if key in ('P', 'S'):
                        jobs[name+'r'] = (pol, text)
    if len(jobs) != 52 or len(set(jobs.values())) != 36:
        raise ValueError('Duplicate or missing checker input')
    for attempt in range(10000):
        seed = f'{PROTOCOL}:{case.domain}:{case.axis}:{attempt}:'
        order = sorted(jobs, key=lambda k: hashlib.sha256((seed+k).encode()).digest())
        if all(abs(order.index(k)-order.index(k[:-1])) >= 3 for k in order if k.endswith('r')):
            return {k: jobs[k] for k in order}
    raise ValueError('No separated schedule')


def manifest():
    jobs = [list(calls(c).items()) for c in CASES]
    return dict(protocol=PROTOCOL, runtime=RUNTIME, weight=prior.WEIGHTS['8B'],
                sources={f: prior.bench.digest(ROOT / f) for f in SOURCES},
                design=prior.probe.fingerprint(jobs), calls=sum(map(len, jobs)),
                contexts=2, policies=2, presentations=2, scenarios=len(jobs), languages=list(LANGS))


def indices(block):
    if block not in ('A', 'B'):
        raise ValueError('Invalid block')
    return range(5) if block == 'A' else range(5, 10)


def run(block, path, llm, device, directory, meta):
    completed = 0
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
                if not isinstance(outcome, checker.Outcome) or not 0 <= elapsed < math.inf or tokens < 1:
                    raise ValueError('Invalid measurement')
            except Exception as exc:
                prior.probe.save(directory, 'stopped', dict(block=block, completed=completed,
                                 scenario=index, key=key, error_type=type(exc).__name__))
                raise
            records.append([key, outcome.value, tokens, round(elapsed * 1000, 3)])
            completed += 1
        prior.probe.save(directory, f'case-{index}', dict(index=index, records=records))
    receipts = {str(i): prior.bench.digest(directory/f'case-{i}.json') for i in indices(block)}
    prior.probe.save(directory, 'complete', dict(block=block, registration=prior.probe.fingerprint(meta),
                     calls=completed, receipts=receipts, sampled_process_mib=device.peak))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block', choices=('A', 'B'))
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
    if llama_cpp.__version__ != RUNTIME or not llama_cpp.llama_supports_gpu_offload():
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
