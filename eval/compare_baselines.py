"""把 Veil 各配置和 Presidio 对照组放在同一张表里：同样的测试集、同样的泄漏口径。

用法：.venv/bin/python eval/compare_baselines.py --split blind2
（先跑 eval/run_all.py --split <split> 和 .venv-presidio/bin/python eval/baseline_presidio.py --splits <split>）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/out"
DOMAINS = ["finance", "healthcare", "legal", "hr", "software"]
GROUPS = [
    ("人名", {"PERSON", "CUSTOMER", "PATIENT", "EMPLOYEE"}),
    ("机构名", {"ORG"}),
    ("证件号、银行卡等带校验位的号码", {"CN_ID", "CARD", "IBAN", "USCC", "SSN"}),
    ("电话、邮箱", {"PHONE", "EMAIL"}),
    ("各类编号、案号、账号", {"ID_NO", "CASE_NO", "ACCOUNT"}),
    ("密码、令牌、内网地址", {"SECRET", "HOST", "IP"}),
    ("地址、项目代号", {"ADDRESS", "CODENAME"}),
]


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "—"


def stats(recs, types=None, lang=None):
    ls = [l for r in recs if lang is None or r["lang"] == lang for l in r["leaks"] if types is None or l["type"] in types]
    return sum(l["leaked"] for l in ls), len(ls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="blind2")
    args = ap.parse_args()
    systems = {}
    pres = json.loads((OUT / f"baseline_presidio_{args.split}.json").read_text())
    systems["Presidio（默认，英文模型）"] = pres["presidio-en"]
    systems["Presidio（加中文模型）"] = pres["presidio-zh"]
    veil = {"rules": [], "rules+dict": [], "rules+dict+llm8b": []}
    for d in DOMAINS:
        res = json.loads((OUT / f"results_domains_{d}_{args.split}.json").read_text())
        for r in res["cases"]:
            if r["cfg"] in veil:
                veil[r["cfg"]].append(r)
    systems["Veil：只用规则"] = veil["rules"]
    systems["Veil：规则 + 名单"] = veil["rules+dict"]
    systems["Veil：规则 + 名单 + 本机模型"] = veil["rules+dict+llm8b"]

    names = list(systems)
    lines = [f"# 和 Presidio 的对照（{args.split}，五个行业）\n",
             "泄漏率 = 敏感字符串原样出现在发往 API 的内容里的比例，越低越好。误伤 = 不在敏感清单里却被替换掉的片段数。\n",
             "| 类型 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, types in GROUPS:
        row = []
        for n in names:
            k, t = stats(systems[n], types)
            row.append(f"{pct(k, t)}")
        lines.append(f"| {label}（{stats(systems[names[0]], types)[1]}） | " + " | ".join(row) + " |")
    for lang, lab in (("cn", "中文文本"), ("en", "英文文本")):
        lines.append(f"| **{lab}合计** | " + " | ".join(pct(*stats(systems[n], lang=lang)) for n in names) + " |")
    lines.append("| **全部** | " + " | ".join(f"**{pct(*stats(systems[n]))}**" for n in names) + " |")
    lines.append("| 误伤（处） | " + " | ".join(str(sum(r["over_mask"] for r in systems[n])) for n in names) + " |")
    md = "\n".join(lines) + "\n"
    (OUT / f"compare_presidio_{args.split}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
