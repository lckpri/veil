"""网关自身的延迟和吞吐（不含外部模型的耗时）。在本机跑，结果用来估算需要多少 GPU。

测四种情况，每种取一批没见过的文本（避开缓存）：
  rules       只用规则识别
  ner         规则 + 本机模型识别（不做内容检查）
  content     再加内容检查：快速检查放行的
  content+rev 快速检查认为违规、需要思考模式复核的
用法：.venv/bin/python eval/bench.py [--n 20]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import yaml  # noqa: E402

import run_eval as E  # noqa: E402
from veil import local_llm  # noqa: E402
from veil.openai_fmt import OpenAIFormat  # noqa: E402


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    pols = yaml.safe_load((ROOT / "eval/domains.yaml").read_text())
    cases = []
    for d in ["finance", "healthcare", "legal", "hr", "software"]:
        E.DATA = ROOT / "eval/domains" / d
        cases += [(d, c) for c in E.load("hard_dev.jsonl")] + [(d, c) for c in E.load("dev.jsonl")]
    # 每次加一个随机前缀，避开所有缓存，测"第一次见到"的真实耗时
    salt = str(time.time_ns())
    res = {}
    model = str(E.MODELS["llm8b"])
    rules_pipe = E.pipeline_for("rules+dict", {"crm": {}})
    for name in ["rules", "ner", "content", "content+rev"]:
        times, chars = [], []
        picked = 0
        for d, c in cases:
            if picked >= args.n:
                break
            text = f"[{salt}-{name}-{picked}] " + c["text"]
            body = {"messages": [{"role": "user", "content": text}]}
            if name == "rules":
                t0 = time.time(); rules_pipe.prepare(body, OpenAIFormat); dt = time.time() - t0
            else:
                pipe = E.pipeline_for("rules+dict+llm8b", c)
                if name != "ner":
                    pipe.policy.sensitive_content = pols[d]["policy"]
                    fast = local_llm.classify_fast(model, pols[d]["policy"], text)
                    if (name == "content+rev") != bool(fast["violates"]):
                        continue  # 按快速检查的结论分到两组
                t0 = time.time(); pipe.prepare(body, OpenAIFormat); dt = time.time() - t0
            times.append(dt); chars.append(len(text)); picked += 1
        if times:
            res[name] = {"n": len(times), "avg_chars": int(statistics.mean(chars)), "p50": round(pct(times, .5), 2),
                         "p90": round(pct(times, .9), 2), "mean": round(statistics.mean(times), 2)}
        print(name, res.get(name), flush=True)
    (ROOT / "eval/out/bench.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
