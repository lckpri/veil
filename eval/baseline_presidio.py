"""对照组：用 Microsoft Presidio 对同一批测试集做脱敏，按同样的口径算泄漏率和误伤。

两种配置：
- presidio-en：默认安装（英文 spaCy 模型 + 内置识别器），大多数海外开源网关就是这么用的
- presidio-zh：中英文都配上 spaCy 模型（中文用 zh_core_web_sm），给它公平一点的条件

需要单独的虚拟环境 .venv-presidio（Presidio 依赖的 spaCy 版本和主环境不兼容）：
  .venv-presidio/bin/python eval/baseline_presidio.py --splits blind2
输出：eval/out/baseline_presidio_<split>.json，再由 eval/compare_baselines.py 汇总
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOMAINS = ["finance", "healthcare", "legal", "hr", "software"]
NUMERIC = {"CN_ID", "CARD", "PHONE", "SSN", "USCC", "ACCOUNT", "IBAN", "ID_NO"}


def build(cfg: str):
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    models = [{"lang_code": "en", "model_name": "en_core_web_sm"}]
    if cfg == "presidio-zh":
        models.append({"lang_code": "zh", "model_name": "zh_core_web_sm"})
    nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy", "models": models}).create_engine()
    return AnalyzerEngine(nlp_engine=nlp, supported_languages=[m["lang_code"] for m in models])


def mask(engine, text: str, lang: str):
    res = engine.analyze(text=text, language=lang)
    res = sorted(res, key=lambda r: (r.start, -(r.end - r.start)))
    out, pos, spans = [], 0, []
    for r in res:
        if r.start < pos:
            continue
        out.append(text[pos:r.start])
        out.append(f"<{r.entity_type}>")
        spans.append(text[r.start:r.end])
        pos = r.end
    out.append(text[pos:])
    return "".join(out), spans


def norm(x: str) -> str:
    return re.sub(r"[\s\-()]", "", x)


def leaked(secret: dict, masked: str) -> bool:
    v = secret["value"]
    if v in masked:
        return True
    return secret["type"] in NUMERIC and norm(v) in norm(masked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="blind2")
    ap.add_argument("--configs", default="presidio-en,presidio-zh")
    args = ap.parse_args()
    for split in args.splits.split(","):
        result = {}
        for cfg in args.configs.split(","):
            eng = build(cfg)
            recs = []
            for d in DOMAINS:
                for line in (ROOT / "eval/domains" / d / f"{split}.jsonl").open(encoding="utf-8"):
                    c = json.loads(line)
                    lang = "zh" if (c["lang"] == "cn" and cfg == "presidio-zh") else "en"
                    masked, spans = mask(eng, c["text"], lang)
                    gt = [s["value"] for s in c["secrets"]]
                    over = sum(1 for sp in spans if not any(norm(sp) in norm(g) or norm(g) in norm(sp) for g in gt))
                    recs.append({"id": c["id"], "domain": d, "lang": c["lang"],
                                 "leaks": [{"type": s["type"], "leaked": leaked(s, masked)} for s in c["secrets"]],
                                 "over_mask": over})
            result[cfg] = recs
            n = sum(len(r["leaks"]) for r in recs)
            k = sum(l["leaked"] for r in recs for l in r["leaks"])
            print(f"{split} {cfg}: leak {k}/{n} = {100 * k / n:.1f}%, over-mask {sum(r['over_mask'] for r in recs)}", flush=True)
        (ROOT / "eval/out" / f"baseline_presidio_{split}.json").write_text(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
