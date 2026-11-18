"""用假上游端到端测网关：上游收到的内容里不能有真实值，客户端收到的要还原。"""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import os

os.environ["VEIL_POLICY"] = os.path.join(os.path.dirname(__file__), "policy_rules_only.yaml")
import veil.server as srv  # noqa: E402

SEEN = []


def fake_upstream(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    SEEN.append(body)
    user = body["messages"][-1]["content"]
    reply = f"收到：{user}"
    if body.get("stream"):
        events = [
            ("message_start", {"type": "message_start", "message": {"id": "m", "content": []}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ]
        for i in range(0, len(reply), 3):
            events.append(("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": reply[i:i + 3]}}))
        events += [("content_block_stop", {"type": "content_block_stop", "index": 0}), ("message_stop", {"type": "message_stop"})]
        sse = "".join(f"event: {e}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n" for e, d in events)
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json={"id": "m", "type": "message", "content": [{"type": "text", "text": reply}]})


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("VEIL_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    transport = httpx.MockTransport(fake_upstream)
    orig = httpx.AsyncClient

    monkeypatch.setattr(srv.httpx, "AsyncClient", lambda *a, **k: orig(transport=transport, **{x: y for x, y in k.items() if x != "transport"}))
    SEEN.clear()
    return TestClient(srv.app), tmp_path / "audit.jsonl"


MSG = "投诉人：张伟，手机13812345678，卡号 4111 1111 1111 1111"


def test_non_stream(client):
    c, log = client
    r = c.post("/v1/messages", json={"model": "x", "max_tokens": 10, "messages": [{"role": "user", "content": MSG}]})
    assert r.status_code == 200
    up = json.dumps(SEEN[0], ensure_ascii=False)
    assert "张伟" not in up and "13812345678" not in up and "4111" not in up
    assert r.json()["content"][0]["text"] == f"收到：{MSG}"
    rec = json.loads(log.read_text().strip())
    assert rec["action"] == "api" and "张伟" not in log.read_text()


def test_stream(client):
    c, _ = client
    with c.stream("POST", "/v1/messages", json={"model": "x", "max_tokens": 10, "stream": True,
                                                  "messages": [{"role": "user", "content": MSG}]}) as r:
        raw = "".join(r.iter_text())
    text = "".join(json.loads(l[5:])["delta"]["text"] for l in raw.splitlines() if l.startswith("data:") and "text_delta" in l)
    assert text == f"收到：{MSG}"
    assert "张伟" not in json.dumps(SEEN[0], ensure_ascii=False)


def test_block(client):
    c, log = client
    r = c.post("/v1/messages", json={"model": "x", "max_tokens": 10, "messages": [{"role": "user", "content": "绝密：并购名单"}]})
    assert r.status_code == 403 and not SEEN
    assert json.loads(log.read_text())["action"] == "block"
