"""Shared offline scoring for the original evaluation and local GPU measurements."""
import re
from typing import Dict, List

NUMERIC = {"CN_ID", "CARD", "PHONE", "SSN", "USCC", "ACCOUNT"}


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
