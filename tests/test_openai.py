"""OpenAI Chat Completions 格式：上游收到的内容里不能有真实值，客户端收到的要还原（含流式、工具调用）。"""
import json
import os
import random
import re

import httpx
import pytest
from fastapi.testclient import TestClient

os.environ["VEIL_POLICY"] = os.path.join(os.path.dirname(__file__), "policy_rules_only.yaml")
import veil.server as srv  # noqa: E402
from veil.mask import Vault  # noqa: E402
from veil.openai_fmt import ChatStreamTransformer, OpenAIFormat  # noqa: E402

SEEN = []


def _reply_for(body):
    last = body["messages"][-1]
    text = last["content"] if isinstance(last["content"], str) else last["content"][0]["text"]
    phs = re.findall(r"\[[A-Z_]+_\d+\]", text)
    return f"已收到：{text}", phs


def fake_upstream(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    SEEN.append(body)
    reply, phs = _reply_for(body)
    args = json.dumps({"to": phs[0] if phs else "", "note": reply}, ensure_ascii=False)
    if body.get("stream"):
        chunks = [{"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}]
        for i in range(0, len(reply), 3):
            chunks.append({"id": "c1", "choices": [{"index": 0, "delta": {"content": reply[i:i + 3]}, "finish_reason": None}]})
        chunks.append({"id": "c1", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "t1", "type": "function", "function": {"name": "send", "arguments": ""}}]}, "finish_reason": None}]})
        for i in range(0, len(args), 4):
            chunks.append({"id": "c1", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[i:i + 4]}}]}, "finish_reason": None}]})
        chunks.append({"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
        sse = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json={"id": "c1", "object": "chat.completion", "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": reply,
        "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "send", "arguments": args}}]}}]})


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("VEIL_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    orig = httpx.AsyncClient
    transport = httpx.MockTransport(fake_upstream)
    monkeypatch.setattr(srv.httpx, "AsyncClient", lambda *a, **k: orig(transport=transport, **{x: y for x, y in k.items() if x != "transport"}))
    SEEN.clear()
    return TestClient(srv.app), tmp_path / "audit.jsonl"


MSG = "投诉人：张伟，手机13812345678，卡号 4111 1111 1111 1111"


def test_chat_non_stream_masks_and_restores(client):
    c, log = client
    r = c.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "system", "content": "你是客服"}, {"role": "user", "content": MSG}]})
    assert r.status_code == 200
    up = json.dumps(SEEN[0], ensure_ascii=False)
    assert "张伟" not in up and "13812345678" not in up and "4111" not in up
    assert SEEN[0]["messages"][0]["role"] == "system" and "placeholder" in SEEN[0]["messages"][0]["content"]
    msg = r.json()["choices"][0]["message"]
    assert msg["content"] == f"已收到：{MSG}"
    args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
    assert args["to"] == "张伟" and args["note"] == f"已收到：{MSG}"
    assert json.loads(log.read_text().strip())["format"] == "openai"


def test_chat_stream_restores_text_and_tool_args(client):
    c, _ = client
    with c.stream("POST", "/v1/chat/completions", json={"model": "m", "stream": True, "messages": [{"role": "user", "content": MSG}]}) as r:
        raw = "".join(r.iter_text())
    text, args = "", ""
    for line in raw.splitlines():
        if line.startswith("data:") and "[DONE]" not in line:
            d = json.loads(line[5:])["choices"][0]["delta"]
            text += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                args += tc.get("function", {}).get("arguments", "")
    assert text == f"已收到：{MSG}"
    assert json.loads(args)["to"] == "张伟"
    assert raw.rstrip().endswith("data: [DONE]")
    assert "张伟" not in json.dumps(SEEN[0], ensure_ascii=False)


def test_tool_call_history_and_tool_results_are_masked(client):
    c, _ = client
    msgs = [
        {"role": "user", "content": "帮我查一下客户：李秀英的账户"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": json.dumps({"name": "李秀英", "phone": "13912345678"}, ensure_ascii=False)}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "李秀英，身份证 11010519491231002X，余额正常"},
        {"role": "user", "content": [{"type": "text", "text": "好的，总结一下"}]},
    ]
    r = c.post("/v1/chat/completions", json={"model": "m", "messages": msgs})
    assert r.status_code == 200
    up = json.dumps(SEEN[0], ensure_ascii=False)
    assert "李秀英" not in up and "11010519491231002X" not in up and "13912345678" not in up
    sent_args = json.loads(SEEN[0]["messages"][2]["tool_calls"][0]["function"]["arguments"])  # [0] 是网关加的说明
    assert sent_args["name"].startswith("[") and sent_args["phone"].startswith("[")


def test_chat_image_blocked(client):
    c, _ = client
    r = c.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "看图"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]}]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "veil_blocked" and not SEEN


def test_chat_stream_transformer_random_splits():
    v = Vault()
    v.placeholder("张伟", "PERSON")
    v.placeholder('A"B', "ORG")
    text = "您好[PERSON_1]，[ORG_1]已处理。"
    args = '{"who": "[PERSON_1]", "org": "[ORG_1]"}'
    for _ in range(40):
        tx = ChatStreamTransformer(v)
        out_t, out_a = "", ""
        cuts = sorted(random.sample(range(1, len(text)), 3)) + [len(text)]
        prev = 0
        for cut in cuts:
            for ch in tx.handle({"choices": [{"index": 0, "delta": {"content": text[prev:cut]}}]}):
                out_t += ch["choices"][0]["delta"].get("content") or ""
            prev = cut
        cuts = sorted(random.sample(range(1, len(args)), 4)) + [len(args)]
        prev = 0
        for cut in cuts:
            for ch in tx.handle({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[prev:cut]}}]}}]}):
                for tc in ch["choices"][0]["delta"].get("tool_calls") or []:
                    out_a += tc["function"]["arguments"]
            prev = cut
        for ch in tx.handle({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}):
            d = ch["choices"][0]["delta"]
            out_t += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                out_a += tc["function"]["arguments"]
        assert out_t == "您好张伟，A\"B已处理。"
        assert json.loads(out_a) == {"who": "张伟", "org": 'A"B'}


def test_user_texts_excludes_assistant():
    body = {"messages": [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "回答"}, {"role": "tool", "content": "工具结果"}]}
    t = OpenAIFormat.user_texts(body)
    assert "问题" in t and "工具结果" in t and "回答" not in t
