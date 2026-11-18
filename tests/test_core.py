import json
import random

import pytest

from veil.analyze import check_code
from veil.config import Policy
from veil.detect import Detector, cn_id_ok, luhn_ok, uscc_ok
from veil.gateway import Pipeline, StreamTransformer, request_texts, restore_response
from veil.mask import Masker, StreamRestorer, Vault, restore

TYPES = ["PERSON", "ORG", "CN_ID", "USCC", "CARD", "ACCOUNT", "SSN", "IBAN", "PHONE", "EMAIL", "SECRET", "IP", "HOST", "CODENAME"]


def pipe(**kw):
    return Pipeline(Policy(mask_types=TYPES, local_only_markers=["绝密", "MNPI"], dictionary={"鲲鹏计划": "CODENAME"}, **kw))


def test_checksums():
    assert cn_id_ok("11010519491231002X")
    assert not cn_id_ok("110105194912310021")
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert uscc_ok("91350100M000100Y43")
    assert not uscc_ok("91350100M000100Y44")


def test_detect_cn_and_en():
    d = Detector({"鲲鹏计划": "CODENAME"})
    text = "投诉人：张伟，身份证11010519491231002X，手机13812345678。本行与华兴精密科技有限公司推进鲲鹏计划。"
    got = {(s.type, s.value) for s in d.detect(text)}
    assert ("PERSON", "张伟") in got
    assert ("CN_ID", "11010519491231002X") in got
    assert ("PHONE", "13812345678") in got
    assert ("ORG", "华兴精密科技有限公司") in got
    assert ("CODENAME", "鲲鹏计划") in got
    en = {(s.type, s.value) for s in d.detect("Dear Mr. John Smith, SSN 123-45-6789, card 4111 1111 1111 1111.")}
    assert ("PERSON", "John Smith") in en and ("SSN", "123-45-6789") in en and ("CARD", "4111 1111 1111 1111") in en


def test_invalid_numbers_not_masked():
    d = Detector()
    assert not [s for s in d.detect("订单号 110105194912310021 金额 1234567890123") if s.type in ("CN_ID", "CARD")]


def test_mask_restore_roundtrip_and_propagation():
    m = Masker(Detector(), TYPES)
    texts = ["投诉人：张伟，手机13812345678", "张伟后来又打来电话。"]
    out, vault, _ = m.mask_texts(texts)
    assert "张伟" not in "".join(out) and "13812345678" not in "".join(out)
    assert out[1].startswith("[PERSON_1]")
    assert restore(out[0], vault) == texts[0]
    assert restore("请联系 PERSON_1", vault) == "请联系 张伟"  # 模型丢了方括号也能还原


def test_stream_restorer_split_placeholder():
    v = Vault()
    v.placeholder("张伟", "PERSON")
    r = StreamRestorer(v)
    text = "您好[PERSON_1]，已处理。"
    for _ in range(50):
        cuts = sorted(random.sample(range(1, len(text)), 4))
        parts = [text[i:j] for i, j in zip([0] + cuts, cuts + [len(text)])]
        out = "".join(r.feed(p) for p in parts) + r.flush()
        assert out == "您好张伟，已处理。"


def test_stream_transformer_json_escape():
    v = Vault()
    v.placeholder('A"B', "ORG")
    tx = StreamTransformer(v)
    evs = tx.handle("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use"}})
    for chunk in ['{"name": "[OR', 'G_1]"}']:
        evs += tx.handle("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": chunk}})
    evs += tx.handle("content_block_stop", {"type": "content_block_stop", "index": 0})
    js = "".join(d["delta"]["partial_json"] for e, d in evs if e == "content_block_delta")
    assert json.loads(js) == {"name": 'A"B'}


def test_pipeline_masks_everywhere_and_skips_thinking():
    body = {
        "model": "m", "system": "客户经理系统",
        "messages": [
            {"role": "user", "content": "投诉人：张伟，卡号 4111 1111 1111 1111"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "张伟", "signature": "sig"},
                                              {"type": "tool_use", "id": "t", "name": "lookup", "input": {"q": "张伟"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "张伟 余额正常"}]},
        ],
    }
    out, vault, dec = pipe().prepare(body)
    assert dec.action == "api"
    texts = "".join(request_texts(out))
    assert "张伟" not in texts and "4111" not in texts
    assert out["messages"][1]["content"][0]["thinking"] == "张伟"  # thinking 原样透传
    resp = {"content": [{"type": "text", "text": "已通知[PERSON_1]"}, {"type": "tool_use", "input": {"to": "[PERSON_1]"}}]}
    back = restore_response(resp, vault)
    assert back["content"][0]["text"] == "已通知张伟" and back["content"][1]["input"]["to"] == "张伟"


def test_routing():
    p = pipe()
    _, _, d = p.prepare({"messages": [{"role": "user", "content": "【绝密】并购方案"}]})
    assert d.action == "block" and "绝密" in d.reason
    _, _, d = pipe(local_endpoint="http://127.0.0.1:11434").prepare({"messages": [{"role": "user", "content": "MNPI attached"}]})
    assert d.action == "local"
    _, _, d = p.prepare({"messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]})
    assert d.action == "block"
    many = "，".join(f"客户：{s}{g}" for s in "王李张刘陈杨黄赵吴周" for g in "伟芳娜敏静丽强磊军洋勇艳杰涛明超秀霞平刚")
    _, _, d = pipe(max_entities_for_api=50).prepare({"messages": [{"role": "user", "content": many}]})
    assert d.action == "block" and "超过上限" in d.reason


@pytest.mark.parametrize("code", [
    "import os\nresult = os.listdir('.')",
    "result = open('/etc/passwd').read()",
    "df.to_csv('/tmp/x.csv')\nresult = 1",
    "result = df.__class__.__bases__",
    "import subprocess",
])
def test_check_code_rejects(code):
    with pytest.raises(ValueError):
        check_code(code)


def test_check_code_allows_pandas():
    check_code("import numpy as np\nresult = df.groupby('branch')['amount'].sum().nlargest(3)")


def test_aliases_and_nicknames_share_placeholder():
    m = Masker(Detector(), TYPES + ["CUSTOMER"])
    out, vault, _ = m.mask_texts(["刘总（刘振邦）来电。江苏远帆新材料股份有限公司（简称“远帆”）的刘总说远帆下周回款。"])
    t = out[0]
    assert "刘" not in t and "远帆" not in t
    assert t.count("[PERSON_1]") == 3  # 刘总 ×2 和 刘振邦 是同一个人
    assert restore(t, vault).count("刘振邦") == 3  # 别称统一还原成全名


def test_public_orgs_and_generic_words_kept():
    d = Detector()
    text = "客户称同期工商银行的利率更高，已通过手机银行提交。Chase and Wells Fargo pay more. 本周总结见附件。"
    assert not [s for s in d.detect(text) if s.type in ("ORG", "PERSON")]


def test_lowercase_chat_names():
    m = Masker(Detector(), TYPES)
    out, _, _ = m.mask_texts(["customer: its dave - David R. Kessler here", "thanks dave, will check. grace period applies"])
    assert "dave" not in out[1].lower() and "grace period" in out[1]


def test_ner_failure_blocks_request():
    p = pipe()

    def boom(_t):
        raise RuntimeError("decode failed")

    p.masker.extra_detect = boom
    out, _, d = p.prepare({"messages": [{"role": "user", "content": "客户：张伟"}]})
    assert out is None and d.action == "block" and "识别失败" in d.reason


def test_policy_generalize_yaml_bool(tmp_path):
    from veil.config import load_policy
    for raw, want in [("off", "off"), ('"off"', "off"), ("org", "org"), ("on", "org")]:
        f = tmp_path / "p.yaml"
        f.write_text(f"mask_types: [PERSON]\ngeneralize: {raw}\n")
        assert load_policy(f).generalize == want


@pytest.mark.parametrize("msg,pw", [
    ("帮我登录内网 OA，账号 liuck，密码是 Abc#2026xy", "Abc#2026xy"),
    ("用 liuck / Abc#2026xy 帮我登一下", "Abc#2026xy"),
    ("帮我登录 OA：liuck，Abc2026xy", "Abc2026xy"),
    ("log me in as lck with Qw9!kLm2zz", "Qw9!kLm2zz"),
    ("user: lck / hunter2pass please sign in", "hunter2pass"),
    ("验证码 582913，帮我登进去", "582913"),
])
def test_login_password_masked_and_restored_into_tool_call(msg, pw):
    body = {"model": "m", "messages": [{"role": "user", "content": msg}]}
    out, vault, d = pipe().prepare(body)
    assert pw not in json.dumps(out, ensure_ascii=False)
    key = next(k for k, v in vault.to_real.items() if v == pw)
    resp = {"content": [{"type": "tool_use", "id": "t", "name": "browser_type", "input": {"selector": "#pwd", "text": f"[{key}]"}}]}
    assert restore_response(resp, vault)["content"][0]["input"]["text"] == pw


def test_login_placeholder_stable_across_turns():
    first = [{"role": "user", "content": "用 liuck / Abc#2026xy 帮我登一下"}]
    _, v1, _ = pipe().prepare({"messages": first})
    more = first + [{"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "login", "input": {"p": "Abc#2026xy"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "登录失败，请重试"}]}]
    out, v2, _ = pipe().prepare({"messages": more})
    assert v1.to_ph["Abc#2026xy"] == v2.to_ph["Abc#2026xy"]
    assert "Abc#2026xy" not in json.dumps(out, ensure_ascii=False)


@pytest.mark.parametrize("text", [
    "对比 2024/05 和 2025/06 的数据，登录量下降",
    "路径 src/main.py 有 bug，login 页面 500",
    "登录失败，错误码 AUTH-4031，版本 v2.3.1-beta",
    "sign in with SSO, commit 9f3a2c1 on feature/login-v2",
    "工单 INC-882140 已关闭，详见 docs/setup，error code 5003",
])
def test_password_heuristics_no_false_positive(text):
    assert not [s for s in Detector().detect(text) if s.type == "SECRET"]


def test_stream_tool_use_password_restored():
    v = Vault()
    v.placeholder("Abc#2026xy", "SECRET")
    tx = StreamTransformer(v)
    evs = tx.handle("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use"}})
    for chunk in ['{"user": "liuck", "pass', 'word": "[SEC', 'RET_1]"}']:
        evs += tx.handle("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": chunk}})
    evs += tx.handle("content_block_stop", {"type": "content_block_stop", "index": 1})
    js = "".join(d["delta"]["partial_json"] for e, d in evs if e == "content_block_delta")
    assert json.loads(js) == {"user": "liuck", "password": "Abc#2026xy"}
