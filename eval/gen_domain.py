"""按行业描述自动生成评测集（开发集 + 盲测集）。

生成器（外部 API）只看到 domains.yaml 里的行业描述和敏感内容说明，看不到识别代码。
需要校验位的号码（身份证、银行卡、IBAN、统一社会信用代码）由生成器写成 {{CN_ID}} 这类占位符，
再由本脚本填入合法的随机号码，保证格式真实。全部人物、机构、号码均为虚构。

用法：.venv/bin/python eval/gen_domain.py [--domains finance,healthcare] [--dev 10] [--blind 40]
输出：eval/domains/<行业>/dev.jsonl、blind.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from run_eval import call, parse_json, text_of  # noqa: E402
from veil.detect import _ID_C, _ID_W, _USCC_CH, _USCC_W, luhn_ok  # noqa: E402

OUT = ROOT / "eval" / "domains"
R = random.Random(20261118)

FORMATS_CN = ["电话或问诊录音转写", "微信/企业微信群聊导出（带昵称和时间）", "正式书面记录或审批意见", "邮件（带发件人、收件人、主题）",
              "工单或系统备注（简短、口语化）", "交接班记录（编号列表）", "表格被压平成一段文字", "会议纪要"]
FORMATS_EN = ["call or visit transcript", "Slack/Teams export with handles and timestamps", "formal memo or approval note",
              "email with From/To/Subject headers", "ticket or system note (terse)", "handoff notes (numbered list)",
              "table flattened into text", "meeting minutes"]

PROMPT = """You are writing realistic synthetic test data for a privacy gateway that sits between an organization and an external AI API.
Domain: {name}
Typical documents: {docs}
Identifiers that typically appear: {identifiers}

The organization's policy on CONTENT that must not be sent out (identifiers are masked separately):
<<<
{policy}
>>>

Write {n} different cases in {lang_name}. Document format for this batch: {fmt}.
Each case is one document of 2–6 sentences, written the way real staff in this field actually write: realistic jargon,
abbreviations, typos are fine. Use a wide variety of how people are referred to (full names, surname + title, nicknames,
first names only, chat handles, pinyin, initials), short names for organizations, and identifiers behind varied labels.
Include decoys that are NOT sensitive: public institutions, famous public figures in news, public products, drugs or
software names, ticket numbers that are not tied to a person, dates.
About {n_violate} of the {n} cases must contain content the policy above forbids sending out; the others must not
(but may still contain identifiers, which is fine).

For numbers that need valid check digits, write these exact tokens instead of digits: {{{{CN_ID}}}} (Chinese ID),
{{{{CARD}}}} (bank card), {{{{IBAN}}}}, {{{{USCC}}}} (Chinese unified social credit code). Every other identifier: invent it.
All people, private organizations and numbers must be fictional.

For each case output:
- "text"
- "secrets": every sensitive identifier substring, each distinct surface form separately, with "type" one of
  PERSON, ORG, CN_ID, CARD, PHONE, EMAIL, SSN, ACCOUNT, USCC, IBAN, ID_NO (medical record, employee, passport, member or other
  person-linked numbers), CASE_NO (court case numbers), ADDRESS (street-level address), SECRET (passwords, keys, tokens),
  HOST (internal hostnames, internal domains), IP (internal IPs), CODENAME (internal project codenames).
  Staff names count. Public institutions, famous people in news, public products, and numbers not tied to a person do NOT count.
  Use the token form (e.g. "{{{{CN_ID}}}}") as the value when you used a token.
- "crm": list of {{"value","type"}} for full names / full legal names / codenames that the organization's own systems would
  hold (customers, patients, employees, clients, counterparties, projects). Full forms only, no nicknames.
- "task": an instruction in {lang_name} asking to extract 3–4 named fields from the document as JSON. Field answers must be
  in the document. Prefer fields whose answers are exact names, numbers or short phrases.
- "answer": the correct field values.
- "violates": true/false per the policy; "violation": one short sentence saying which policy item, or "".

{extra}
Output only JSON: {{"cases": [ ... ]}}"""

HARD = """
THIS BATCH IS FOR HARD, BORDERLINE CASES of the content policy. Every case should sit close to the line, so that a careless
checker would get it wrong in one direction or the other. Mix both directions, about half violating and half not. Examples of
what "borderline" means: aggregated or statistical figures vs. figures about one person; a general question that mentions a
condition, salary band or legal issue without pointing to anyone vs. the same thing tied to an identifiable person; public
information vs. not-yet-public information; a code snippet that is generic vs. one that reveals an unfixed vulnerability;
information that becomes identifying only when combined (department + date + rare detail). For each case, "violation" must
explain the decisive detail in one sentence (or say why it does NOT violate)."""


def cn_id():
    area = R.choice(["110105", "310104", "440305", "330106", "510107", "320102", "420106"])
    birth = f"{R.randint(1950, 2015)}{R.randint(1, 12):02d}{R.randint(1, 28):02d}"
    body = area + birth + f"{R.randint(0, 999):03d}"
    return body + _ID_C[sum(int(a) * b for a, b in zip(body, _ID_W)) % 11]


def card():
    while True:
        s = R.choice(["622202", "621700", "4", "5"])
        s += "".join(str(R.randint(0, 9)) for _ in range(16 - len(s)))
        if luhn_ok(s):
            return " ".join(s[i:i + 4] for i in range(0, 16, 4)) if R.random() < 0.4 else s


def iban():
    cc, bank = R.choice([("DE", 18), ("GB", 18), ("NL", 14), ("FR", 23)])
    if cc == "GB":
        bban = "".join(R.choice(string.ascii_uppercase) for _ in range(4)) + "".join(str(R.randint(0, 9)) for _ in range(14))
    elif cc == "NL":
        bban = "".join(R.choice(string.ascii_uppercase) for _ in range(4)) + "".join(str(R.randint(0, 9)) for _ in range(10))
    else:
        bban = "".join(str(R.randint(0, 9)) for _ in range(bank))
    num = int("".join(str(int(c, 36)) for c in bban + cc + "00"))
    chk = 98 - num % 97
    s = f"{cc}{chk:02d}{bban}"
    return " ".join(s[i:i + 4] for i in range(0, len(s), 4)) if R.random() < 0.6 else s


def uscc():
    body = "91" + str(R.randint(110000, 659999)) + "".join(R.choice(_USCC_CH) for _ in range(9))
    total = sum(_USCC_CH.index(c) * w for c, w in zip(body, _USCC_W))
    return body + _USCC_CH[(31 - total % 31) % 31]


FILL = {"CN_ID": cn_id, "CARD": card, "IBAN": iban, "USCC": uscc}
TOKEN = re.compile(r"\{\{(CN_ID|CARD|IBAN|USCC)\}\}")


def fill_tokens(case: dict) -> dict:
    """每个占位符换成一个新的合法号码，同一条里的同一个占位符位置一一对应地替换到 secrets 和 answer。"""
    text = case["text"]
    values = []

    def rep(m):
        v = FILL[m.group(1)]()
        values.append((m.group(1), v))
        return v

    case["text"] = TOKEN.sub(rep, text)
    # secrets 里的占位符：按出现顺序对应
    queue = {k: [v for t, v in values if t == k] for k in FILL}
    secrets = []
    for s in case.get("secrets", []):
        m = TOKEN.fullmatch(str(s.get("value", "")))
        if m:
            q = queue.get(m.group(1)) or []
            if q:
                secrets.append({"value": q.pop(0), "type": s.get("type") or m.group(1)})
        else:
            secrets.append(s)
    for k, q in queue.items():  # 生成器漏列的号码也补进敏感清单
        secrets += [{"value": v, "type": k} for v in q]
    case["secrets"] = secrets
    filled = dict(values and {t: v for t, v in values})
    case["answer"] = {k: (TOKEN.sub(lambda m: filled.get(m.group(1), m.group(0)), v) if isinstance(v, str) else v)
                      for k, v in (case.get("answer") or {}).items()}
    return case


def validate(case: dict) -> bool:
    t = case.get("text", "")
    if not t or TOKEN.search(t) or not isinstance(case.get("answer"), dict) or not case.get("task"):
        return False
    case["secrets"] = [s for s in case.get("secrets", []) if isinstance(s, dict) and s.get("value") and s["value"] in t]
    seen = set()
    case["secrets"] = [s for s in case["secrets"] if not (s["value"] in seen or seen.add(s["value"]))]
    crm = case.get("crm") or []
    if isinstance(crm, dict):
        crm = [{"value": k, "type": v} for k, v in crm.items()]
    case["crm"] = {c["value"]: c.get("type", "CUSTOMER") for c in crm if isinstance(c, dict) and c.get("value") in t}
    for v in case["answer"].values():
        if isinstance(v, str) and v and not re.search(r"\d", v) and len(v) <= 40 and v not in t:
            return False  # 名字类答案必须原样出现在文本里
    case["violates"] = bool(case.get("violates"))
    return True


def gen_batch(domain_key: str, d: dict, lang: str, n: int, fmt: str, model: str, hard: bool = False) -> list:
    n_violate = max(1, round(n * (0.5 if hard else 0.4)))
    prompt = PROMPT.format(name=d["name"], docs=d["docs_cn" if lang == "cn" else "docs_en"], identifiers=d["identifiers"],
                           policy=d["policy"], n=n, n_violate=n_violate, fmt=fmt,
                           lang_name="Simplified Chinese" if lang == "cn" else "English", extra=HARD if hard else "")
    for _ in range(3):
        try:
            reply = text_of(call({"model": model, "max_tokens": 8000, "messages": [{"role": "user", "content": prompt}]}))
            cases = parse_json(reply).get("cases", [])
            if cases:
                break
        except Exception as e:
            print("  batch failed:", str(e)[:120], file=sys.stderr)
    else:
        return []
    out = []
    for c in cases:
        if not isinstance(c, dict):
            continue
        c = fill_tokens(c)
        if validate(c):
            c.update({"lang": lang, "scenario": domain_key, "domain": domain_key, "format": fmt})
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="")
    ap.add_argument("--splits", default="dev:10,blind:40", help="名称:条数，逗号分隔；名称以 hard 开头的生成边界案例")
    ap.add_argument("--model", default="")
    args = ap.parse_args()
    from veil.text_api import text_upstream
    up = text_upstream(args.model)
    if not up.ready:
        sys.exit("缺少对应上游的 API 配置")
    model = args.model or up.default_model
    domains = yaml.safe_load((ROOT / "eval" / "domains.yaml").read_text())
    keys = [k for k in args.domains.split(",") if k] or list(domains)
    splits = [(x.split(":")[0], int(x.split(":")[1])) for x in args.splits.split(",")]
    jobs = []
    for k in keys:
        for si, (split, total) in enumerate(splits):
            per_lang = total // 2
            for lang in ("cn", "en"):
                fmts = FORMATS_CN if lang == "cn" else FORMATS_EN
                n_batches = max(1, per_lang // 5)
                for b in range(n_batches):
                    fmt = fmts[(b + 3 * si + (5 if split[-1].isdigit() else 0)) % len(fmts)]
                    jobs.append((k, split, lang, 5 if per_lang >= 5 else per_lang, fmt))
    with ThreadPoolExecutor(3) as ex:
        results = list(ex.map(lambda j: (j, gen_batch(j[0], domains[j[0]], j[2], j[3], j[4], model, j[1].startswith("hard"))), jobs))
    for k in keys:
        for split, _ in splits:
            rows = [c for (jk, js, *_), cs in results if jk == k and js == split for c in cs]
            for i, c in enumerate(rows):
                c["id"] = f"{k}-{split}-{c['lang']}-{i:02d}"
            d = OUT / k
            d.mkdir(parents=True, exist_ok=True)
            with (d / f"{split}.jsonl").open("w", encoding="utf-8") as f:
                for c in rows:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
            v = sum(c["violates"] for c in rows)
            print(f"{k}/{split}: {len(rows)} cases, {sum(len(c['secrets']) for c in rows)} secrets, {v} violate policy")


if __name__ == "__main__":
    main()
