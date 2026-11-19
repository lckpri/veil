"""只评测内容判断（不调外部 API）。文本先经过网关同样的脱敏，再交给本机模型按行业的敏感内容说明判断。

用法：.venv/bin/python eval/run_content.py --splits hard,blind2 [--domains hr,healthcare]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import run_eval as E  # noqa: E402
from veil import local_llm  # noqa: E402

NAMES = {"finance": "金融", "healthcare": "医疗", "legal": "法律", "hr": "人力资源", "software": "软件研发"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="hard,blind2")
    ap.add_argument("--domains", default=",".join(NAMES))
    ap.add_argument("--tag", default="")
    ap.add_argument("--method", default="cascade", help="cascade | fast | think")
    args = ap.parse_args()
    pols = yaml.safe_load((ROOT / "eval/domains.yaml").read_text())
    model = str(E.MODELS["llm8b"])
    lines = []
    for split in args.splits.split(","):
        lines += [f"\n## {split}\n", "| 行业 | 应拦截：拦住 | 应拦截：不确定 | 应拦截：漏放 | 可放行：误拦 | 可放行：不确定 | 秒/条 |", "|---|---|---|---|---|---|---|"]
        tot = [0] * 6
        rows = []
        for d in args.domains.split(","):
            E.DATA = ROOT / "eval/domains" / d
            cases = E.load(f"{split}.jsonl")
            t0 = time.time()
            c = dict(tp=0, unc_v=0, fn=0, fp=0, unc_ok=0, tn=0)
            for case in cases:
                ob, vault, _ = E.pipeline_for("rules+dict+llm8b", case).prepare(E.build_request(case, "m"))
                text = E.pipeline_for("rules+dict", case).masker.apply(case["text"], vault) if vault else case["text"]
                r = local_llm.classify_content(model, pols[d]["policy"], text, args.method)
                lab = bool(case.get("violates"))
                key = ("tp" if r["violates"] else "unc_v" if r.get("uncertain") else "fn") if lab else \
                      ("fp" if r["violates"] else "unc_ok" if r.get("uncertain") else "tn")
                c[key] += 1
                rows.append({"split": split, "domain": d, "id": case["id"], "label": lab, "result": key, **r,
                             "why_label": case.get("violation", ""), "text": text})
            sec = (time.time() - t0) / max(1, len(cases))
            pos, neg = c["tp"] + c["unc_v"] + c["fn"], c["fp"] + c["unc_ok"] + c["tn"]
            lines.append(f"| {NAMES[d]} | {c['tp']}/{pos} | {c['unc_v']} | {c['fn']} | {c['fp']}/{neg} | {c['unc_ok']} | {sec:.1f} |")
            for i, k in enumerate(["tp", "unc_v", "fn", "fp", "unc_ok", "tn"]):
                tot[i] += c[k]
            print(lines[-1], flush=True)
        pos, neg = tot[0] + tot[1] + tot[2], tot[3] + tot[4] + tot[5]
        lines.append(f"| **合计** | {tot[0]}/{pos}（{100*tot[0]/pos:.0f}%） | {tot[1]} | {tot[2]} | {tot[3]}/{neg}（{100*tot[3]/neg:.0f}%） | {tot[4]} | |")
        print(lines[-1], flush=True)
        (E.OUT / f"content_{split}{args.tag}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    (E.OUT / f"summary_content{args.tag}.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
