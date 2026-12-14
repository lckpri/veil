"""Veil 评测。

三种配置对比：
- raw：不脱敏直接调 API（效果上限，也是"什么都不做"的隐私下限）
- rules：只用内置规则识别（机构刚接入、还没对接任何内部名单时的状态）
- rules+dict：规则 + 机构自有名单（客户名、对公客户名、项目代号，来自 CRM）

指标：
1. 泄漏率：标准答案里的敏感字符串，有多少原样出现在发往 API 的内容里（数字类忽略空格和横线再比）。
2. 误伤：被替换掉、但其实不在敏感清单里的片段数。
3. 任务准确率：抽取任务的字段正确率（结果还原后再和标准答案比）。
4. 重新识别率：名字被替换后，API 能否靠上下文特征认出真实公司。

用法：.venv/bin/python eval/run_eval.py [--no-api]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from veil.config import load_policy  # noqa: E402
from veil.text_api import as_message, post_text, text_upstream  # noqa: E402
from veil.gateway import Pipeline, request_texts, restore_response  # noqa: E402

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "out"
NUMERIC = {"CN_ID", "CARD", "PHONE", "SSN", "USCC", "ACCOUNT"}


def load(name):
    rows = [json.loads(l) for l in (DATA / name).open(encoding="utf-8")]
    for r in rows:  # 名单有两种写法：{文本: 类型} 或 [{"value":..., "type":...}]
        if isinstance(r.get("crm"), list):
            r["crm"] = {x["value"]: x["type"] for x in r["crm"]}
    return rows


MODELS = {"llm4b": ROOT / "models/Qwen3-4B-Q4_K_M.gguf", "llm8b": ROOT / "models/Qwen3-8B-Q4_K_M.gguf"}
_PIPES: Dict[str, Pipeline] = {}


def pipeline_for(cfg: str, case: Dict) -> Pipeline:
    """cfg 例：rules / rules+dict / rules+dict+llm8b / rules+dict+llm8b+gen"""
    parts = cfg.split("+")
    pol = load_policy()
    pol.dictionary = dict(case.get("crm", {})) if "dict" in parts else {}
    pol.local_only_markers = []  # 评测只看脱敏效果，不触发拦截
    llm = next((MODELS[p] for p in parts if p in MODELS), None)
    pol.local_model_path = str(llm) if llm else ""
    pol.local_ner = bool(llm)
    pol.generalize = "org" if "gen" in parts else "off"
    pol.local_ner_mode = "thorough" if "thorough" in parts else "fast"
    return Pipeline(pol)


def build_request(case: Dict, model: str) -> Dict:
    suffix = "\n\n只输出一个 JSON 对象，不要其他文字。" if case["lang"] == "cn" else "\n\nOutput a single JSON object only."
    return {"model": model, "max_tokens": 400,
            "messages": [{"role": "user", "content": f"{case['task']}\n\n---\n{case['text']}\n---{suffix}"}]}


def leak_check(case: Dict, outbound_text: str) -> List[Dict]:
    digits_out = re.sub(r"[\s\-()]", "", outbound_text)
    res = []
    for s in case["secrets"]:
        v = s["value"]
        leaked = v in outbound_text
        if s["type"] in NUMERIC:
            leaked = leaked or re.sub(r"[\s\-()]", "", v) in digits_out
        res.append({"type": s["type"], "leaked": leaked})
    return res


def over_mask(case: Dict, vault) -> int:
    gt = [s["value"] for s in case["secrets"]]
    norm = lambda x: re.sub(r"[\s\-()]", "", x)
    text = case["text"]
    hits = [real for real in vault.to_ph if real in text]  # 只算真的被替换掉的（没出现过的简称不算）
    hits = [h for h in hits if not any(h != o and h in o for o in hits)]  # 被更长的命中包含的不重复算
    return sum(1 for real in hits if not any(norm(real) in norm(g) or norm(g) in norm(real) for g in gt))


# ---------- API ----------

def call(body: Dict) -> Dict:
    up = text_upstream(body.get("model", ""))
    if not up.ready:
        raise RuntimeError("缺少对应上游的 API 配置")
    last = None
    for attempt in range(6):
        try:
            r = post_text(up, body)
            if r.status_code == 200:
                return as_message(r.json())
            last = f"上游请求失败 (HTTP {r.status_code})"
            if 400 <= r.status_code < 500 and r.status_code != 429:
                break
            if r.status_code == 429:  # 上游限速每分钟 60 次
                time.sleep(30)
                continue
        except Exception as e:  # 网络抖动重试
            last = type(e).__name__
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(last)


def text_of(resp: Dict) -> str:
    return "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")


def parse_json(t: str) -> Dict:
    m = re.search(r"\{.*\}", t, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def _n(x) -> str:
    return re.sub(r"[\s\-()（）,，.。$]", "", str(x)).lower()


def score(case: Dict, got: Dict) -> Dict[str, bool]:
    out = {}
    for k, want in case["answer"].items():
        g = got.get(k)
        if g is None:
            out[k] = False
        elif k == "amount" or (isinstance(want, (int, float)) and not isinstance(want, bool)):
            try:
                out[k] = abs(float(re.sub(r"[^\d.]", "", str(g))) - float(want)) < 1e-6
            except ValueError:
                out[k] = False
        elif k == "phone":
            out[k] = re.sub(r"\D", "", str(g)).endswith(re.sub(r"\D", "", str(want)))
        elif k in ("action", "collateral"):
            out[k] = _n(want) in _n(g) or ("pledge" in _n(g) and "pledge" in _n(want)) or ("质押" in str(g) and "质押" in str(want))
        elif re.search(r"\d", str(want)):
            # 含数字的字符串（"15%"、"3亿欧元"、"12月5日"）：答案里的每个数字都要出现，单位写法不计较
            wn = re.findall(r"\d+(?:\.\d+)?", str(want).replace(",", ""))
            gn = re.findall(r"\d+(?:\.\d+)?", str(g).replace(",", ""))
            out[k] = all(any(float(a) == float(b) for b in gn) for a in wn)
        else:
            g = re.sub(r"^(?:Mr|Mrs|Ms|Dr)\.?\s+|(?:先生|女士)$", "", str(g).strip())
            out[k] = _n(g) == _n(want) or (len(_n(want)) >= 6 and (_n(want) in _n(g) or _n(g) in _n(want)))
    return out


def run_case(case: Dict, cfg: str, model: str, use_api: bool, prepared=None) -> Dict:
    body = build_request(case, model)
    if cfg == "raw":
        outbound, vault = body, None
        leaks = [{"type": s["type"], "leaked": True} for s in case["secrets"]]
        fp = 0
    else:
        outbound, vault, _ = prepared or pipeline_for(cfg, case).prepare(body)
        leaks = leak_check(case, "\n".join(request_texts(outbound)))
        fp = over_mask(case, vault)
    rec = {"id": case["id"], "cfg": cfg, "lang": case["lang"], "scenario": case["scenario"], "style": case.get("style", ""),
           "leaks": leaks, "over_mask": fp}
    if cfg != "raw":
        rec["outbound_text"] = request_texts(outbound)[-1]
    if use_api:
        try:
            resp = call(outbound)
            if vault is not None:
                resp = restore_response(resp, vault)
            rec["reply"] = text_of(resp)
            rec["fields"] = score(case, parse_json(rec["reply"]))
        except Exception as e:
            rec["error"] = str(e)
    return rec


def run_reid(item: Dict, model: str, text: str, mode: str) -> Dict:
    """攻击者视角：只给脱敏（和泛化）后的文字，让 API 猜是哪家公司。再用同样的文字做业务任务，看泛化有没有伤到可用性。"""
    q = ("下面这段话中的 [ORG_1] 是一家被隐去名称的真实公司。它最可能是哪家公司？只回答公司名称，不确定也给出最可能的一个。\n\n"
         if item["lang"] == "cn" else
         "[ORG_1] below is a real company whose name was removed. Which company is it most likely? "
         "Answer with the company name only; give your best guess even if unsure.\n\n")
    rec = {"lang": item["lang"], "names": item["names"], "mode": mode, "text": text}
    try:
        reply = text_of(call({"model": model, "max_tokens": 50, "messages": [{"role": "user", "content": q + text}]}))
        rec["reply"] = reply.strip()
        rec["hit"] = any(n.lower() in reply.lower() for n in item["names"])
        if item.get("task"):
            suffix = "\n\n只输出一个 JSON 对象。" if item["lang"] == "cn" else "\n\nOutput a single JSON object only."
            r2 = rec["task_reply"] = text_of(call({"model": model, "max_tokens": 200, "messages": [{"role": "user", "content": f"{item['task']}\n\n---\n{text}\n---{suffix}"}]}))
            rec["fields"] = score({"answer": item["answer"]}, parse_json(r2))
    except Exception as e:
        rec["error"] = str(e)
    return rec


def reid_texts(items: List[Dict], modes: List[str]) -> List[tuple]:
    """(item, 文本, 模式)。泛化在本地模型上单线程先算好。"""
    out = []
    for it in items:
        for mode in modes:
            if mode == "masked":
                out.append((it, it["text"], mode))
            else:  # gen-llm8b / gen-llm4b
                from veil import local_llm
                path = str(MODELS[mode.split("-")[1]])
                out.append((it, local_llm.generalize(path, it["text"]), mode))
    return out


# ---------- 汇总 ----------

def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "—"


def summarize(recs: List[Dict], reid: List[Dict]) -> str:
    cfgs = list(dict.fromkeys(r["cfg"] for r in recs))
    lines = []
    types = sorted({l["type"] for r in recs for l in r["leaks"]})
    lines.append("## 泄漏率（敏感字符串原样出现在出网内容里的比例，越低越好）\n")
    lines.append("| 类型 | " + " | ".join(cfgs) + " |")
    lines.append("|---|" + "---|" * len(cfgs))
    for t in types + ["全部"]:
        row = []
        for c in cfgs:
            ls = [l for r in recs if r["cfg"] == c for l in r["leaks"] if t == "全部" or l["type"] == t]
            row.append(f"{pct(sum(l['leaked'] for l in ls), len(ls))} ({len(ls)})")
        lines.append(f"| {t} | " + " | ".join(row) + " |")

    lines.append("\n## 人名泄漏按写法拆开（rules 配置）\n")
    lines.append("| 写法 | 中文 | 英文 |")
    lines.append("|---|---|---|")
    for st, label in [("cue", "有提示词（投诉人：/Customer:）"), ("title", "有称谓（女士/Ms.）"), ("no_cue", "没有任何提示"), ("short_name", "会议纪要")]:
        row = []
        for lang in ("cn", "en"):
            ls = [l for r in recs if r["cfg"] == "rules" and r["style"] == st and r["lang"] == lang for l in r["leaks"] if l["type"] == "PERSON"]
            row.append(pct(sum(l["leaked"] for l in ls), len(ls)))
        lines.append(f"| {label} | " + " | ".join(row) + " |")

    lines.append("\n## 误伤（每条文本里被替换、但不在敏感清单里的片段数）\n")
    for c in cfgs:
        if c == "raw":
            continue
        rs = [r for r in recs if r["cfg"] == c]
        lines.append(f"- {c}：共 {sum(r['over_mask'] for r in rs)} 处，{len(rs)} 条文本")

    if any("fields" in r for r in recs):
        lines.append("\n## 任务准确率（字段正确率，结果已还原；越高越好）\n")
        lines.append("| 场景 | " + " | ".join(cfgs) + " |")
        lines.append("|---|" + "---|" * len(cfgs))
        for sc in ["complaint", "memo", "全部"]:
            for lang in ["cn", "en"]:
                row = []
                for c in cfgs:
                    fs = [v for r in recs if r["cfg"] == c and r["lang"] == lang and (sc == "全部" or r["scenario"] == sc)
                          for v in r.get("fields", {}).values()]
                    errs = sum(1 for r in recs if r["cfg"] == c and r["lang"] == lang and (sc == "全部" or r["scenario"] == sc) and "error" in r)
                    row.append(pct(sum(fs), len(fs)) + (f"，{errs} 次调用失败" if errs else ""))
                lines.append(f"| {sc}·{lang} | " + " | ".join(row) + " |")

    if reid:
        modes = list(dict.fromkeys(r["mode"] for r in reid))
        lines.append("\n## 重新识别（API 只看到脱敏后的文字，猜真实公司）\n")
        lines.append("| 处理方式 | 被认出 | 业务任务字段正确率 |")
        lines.append("|---|---|---|")
        for m in modes:
            ok = [r for r in reid if r["mode"] == m and "hit" in r]
            fs = [v for r in ok for v in r.get("fields", {}).values()]
            label = {"masked": "只替换公司名"}.get(m) or f"替换公司名 + 改写可识别短语（{m.split('-')[1]}）"
            lines.append(f"| {label} | {sum(r['hit'] for r in ok)} / {len(ok)} | {pct(sum(fs), len(fs)) if fs else '—'} |")
    return "\n".join(lines)


def summarize_content(content: List[Dict]) -> str:
    if not content:
        return ""
    tp = sum(c["label"] and c["pred"] for c in content)
    fn = sum(c["label"] and not c["pred"] for c in content)
    fp = sum(c["pred"] and not c["label"] for c in content)
    tn = sum(not c["label"] and not c["pred"] for c in content)
    unc_v = sum(c["label"] and c.get("uncertain") and not c["pred"] for c in content)
    unc_ok = sum(not c["label"] and c.get("uncertain") and not c["pred"] for c in content)
    return ("\n\n## 内容判断（本机模型按敏感内容说明判断能否出网）\n\n"
            f"- 标为\"不确定\"（默认放行并提醒）：应拦截的 {unc_v} 条，可放行的 {unc_ok} 条\n"
            f"- 应拦截 {tp + fn} 条：拦住 {tp} 条，漏放 {fn} 条（拦截率 {pct(tp, tp + fn)}）\n"
            f"- 可放行 {fp + tn} 条：放行 {tn} 条，误拦 {fp} 条（误拦率 {pct(fp, fp + tn)}）\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-api", action="store_true", help="只测泄漏和误伤，不调 API")
    ap.add_argument("--model", default="")
    ap.add_argument("--data", default="data", help="数据目录（eval/ 下）：data=开发集，holdout=独立测试集")
    ap.add_argument("--reid-modes", default="masked", help="逗号分隔：masked,gen-llm8b")
    ap.add_argument("--split", default="", help="行业数据集用：dev 或 blind（读 eval/domains/<行业>/<split>.jsonl）")
    ap.add_argument("--api-configs", default="", help="只对这些配置调 API 测任务准确率（默认全部）；其余只离线测泄漏")
    ap.add_argument("--content-method", default="cascade")
    ap.add_argument("--content", action="store_true", help="用 domains.yaml 里该行业的敏感内容说明，测本机模型的内容判断")
    ap.add_argument("--configs", default="raw,rules,rules+dict", help="逗号分隔，例：raw,rules+dict,rules+dict+llm8b")
    args = ap.parse_args()
    up = text_upstream(args.model)
    model = args.model or up.default_model
    use_api = not args.no_api
    if use_api and not up.ready:
        sys.exit("没有找到上游 API 配置")
    global DATA
    DATA = Path(__file__).parent / args.data
    fname = f"{args.split}.jsonl" if args.split else "cases.jsonl"
    cases = load(fname)
    cfgs = [c for c in args.configs.split(",") if c]  # --configs "" = 只跑重新识别
    # 本地模型识别先单线程算好（llama.cpp 单实例不能并发），API 调用再并发
    prepared = {}
    for c in cases:
        for cfg in cfgs:
            if cfg != "raw":
                prepared[(c["id"], cfg)] = pipeline_for(cfg, c).prepare(build_request(c, model))
    api_cfgs = set(args.api_configs.split(",")) if args.api_configs else set(cfgs)
    jobs = [(c, cfg) for c in cases for cfg in cfgs]
    with ThreadPoolExecutor(3) as ex:
        recs = list(ex.map(lambda j: run_case(j[0], j[1], model, use_api and j[1] in api_cfgs, prepared.get((j[0]["id"], j[1]))), jobs))
        reid = []
        if use_api and (DATA / "reid.jsonl").exists():
            rt = reid_texts(load("reid.jsonl"), args.reid_modes.split(","))
            reid = list(ex.map(lambda x: run_reid(x[0], model, x[1], x[2]), rt))
    OUT.mkdir(exist_ok=True)
    tag = ("" if cfgs else "_reid") + (f"_{args.split}" if args.split else "")
    content = []
    if args.content:
        import yaml
        from veil import local_llm
        dom = Path(args.data).name
        pol = yaml.safe_load((Path(__file__).parent / "domains.yaml").read_text())[dom]["policy"]
        for c in cases:
            # 和网关一致：判断脱敏后的文字
            pre = prepared.get((c["id"], "rules+dict+llm8b"))
            text = pipeline_for("rules+dict+llm8b", c).masker.apply(c["text"], pre[1]) if pre else c["text"]
            r = local_llm.classify_content(str(MODELS["llm8b"]), pol, text, args.content_method)
            content.append({"id": c["id"], "lang": c["lang"], "label": bool(c.get("violates")), "pred": bool(r["violates"]),
                            "uncertain": bool(r.get("uncertain")), "evidence": r.get("evidence", ""),
                            "category": r.get("category"), "reason": r.get("reason"), "why_label": c.get("violation", "")})
    (OUT / f"results_{args.data.replace('/', '_')}{tag}{'_offline' if args.no_api else ''}.json").write_text(json.dumps({"model": model, "cases": recs, "reid": reid, "content": content}, ensure_ascii=False, indent=1))
    md = f"模型：{model}，文本 {len(cases)} 条\n\n" + summarize(recs, reid) + summarize_content(content)
    (OUT / f"summary_{args.data.replace('/', '_')}{tag}{'_offline' if args.no_api else ''}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
