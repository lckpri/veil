"""跨行业评测：对 eval/domains/ 下每个行业跑同一套指标，汇总成一张表。

用法：
  .venv/bin/python eval/run_all.py --split blind            # 调 API 测任务准确率（raw 和最终配置）
  .venv/bin/python eval/run_all.py --split dev --no-api     # 只离线测泄漏和内容判断
输出：eval/out/summary_cross_domain_<split>.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "out"
CONFIGS = "raw,rules,rules+dict,rules+dict+llm8b"
FINAL = "rules+dict+llm8b"
NAMES = {"finance": "金融", "healthcare": "医疗", "legal": "法律", "hr": "人力资源", "software": "软件研发"}


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "—"


def leak(recs, cfg, types=None, exclude=None):
    ls = [l for r in recs if r["cfg"] == cfg for l in r["leaks"]
          if (types is None or l["type"] in types) and (exclude is None or l["type"] not in exclude)]
    return sum(l["leaked"] for l in ls), len(ls)


def acc(recs, cfg):
    fs = [v for r in recs if r["cfg"] == cfg for v in r.get("fields", {}).values()]
    return sum(fs), len(fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="blind")
    ap.add_argument("--no-api", action="store_true")
    ap.add_argument("--domains", default=",".join(NAMES))
    args = ap.parse_args()
    domains = args.domains.split(",")
    for d in domains:
        cmd = [sys.executable, str(ROOT / "eval/run_eval.py"), "--data", f"domains/{d}", "--split", args.split,
               "--configs", CONFIGS, "--api-configs", f"raw,{FINAL}", "--content"]
        if args.no_api:
            cmd.append("--no-api")
        print("running", d, flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stderr[-2000:])
            sys.exit(f"{d} 评测失败")

    tag = f"_{args.split}" + ("_offline" if args.no_api else "")
    rows, tot = [], {}
    person = {"PERSON", "CUSTOMER", "PATIENT", "EMPLOYEE"}
    checksum = {"CN_ID", "CARD", "IBAN", "USCC", "SSN"}
    for d in domains:
        res = json.loads((OUT / f"results_domains_{d}{tag}.json").read_text())
        recs, content = res["cases"], res.get("content", [])
        n = len({r["id"] for r in recs})
        l_rules, l_dict, l_final = leak(recs, "rules"), leak(recs, "rules+dict"), leak(recs, FINAL)
        l_person, l_ck = leak(recs, FINAL, person), leak(recs, FINAL, checksum)
        l_secret = leak(recs, FINAL, {"SECRET"})
        fp = sum(r["over_mask"] for r in recs if r["cfg"] == FINAL)
        a_raw, a_fin = acc(recs, "raw"), acc(recs, FINAL)
        tp = sum(c["label"] and c["pred"] for c in content)
        fn = sum(c["label"] and not c["pred"] for c in content)
        fpc = sum(c["pred"] and not c["label"] for c in content)
        tn = sum(not c["label"] and not c["pred"] for c in content)
        rows.append((NAMES.get(d, d), n, l_rules, l_dict, l_final, l_person, l_ck, l_secret, fp, a_raw, a_fin, (tp, tp + fn), (fpc, fpc + tn)))
    lines = [f"# 跨行业评测（{args.split}）\n",
             "泄漏率 = 敏感字符串原样出现在发往 API 的内容里的比例。最终配置 = 规则 + 使用单位名单 + 本机 Qwen3-8B。",
             "内容判断 = 本机模型按该行业的敏感内容说明（eval/domains.yaml）判断能否出网。\n",
             "| 行业 | 文本 | 泄漏：只用规则 | 泄漏：+名单 | 泄漏：最终配置 | 其中人名 | 其中带校验位号码 | 其中密码令牌 | 误伤（处） | 任务准确率：不脱敏 → 最终配置 | 内容判断：拦截率 | 内容判断：误拦率 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    agg = [0] * 20
    for (name, n, lr, ld, lf, lp, lc, ls, fp, ar, af, blk, fpr) in rows:
        lines.append(f"| {name} | {n} | {pct(*lr)} | {pct(*ld)} | {pct(*lf)} | {pct(*lp)} | {pct(*lc)} | {pct(*ls)} | {fp} | "
                     f"{pct(*ar)} → {pct(*af)} | {pct(*blk)}（{blk[0]}/{blk[1]}） | {pct(*fpr)}（{fpr[0]}/{fpr[1]}） |")
        for i, (a, b) in enumerate([lr, ld, lf, lp, lc, ls, ar, af, blk, fpr]):
            agg[2 * i] += a
            agg[2 * i + 1] += b
    g = [(agg[2 * i], agg[2 * i + 1]) for i in range(10)]
    total_fp = sum(r[8] for r in rows)
    lines.append(f"| **合计** | {sum(r[1] for r in rows)} | {pct(*g[0])} | {pct(*g[1])} | **{pct(*g[2])}** | {pct(*g[3])} | {pct(*g[4])} | "
                 f"{pct(*g[5])} | {total_fp} | {pct(*g[6])} → {pct(*g[7])} | {pct(*g[8])} | {pct(*g[9])} |")
    md = "\n".join(lines) + "\n"
    (OUT / f"summary_cross_domain{tag}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
