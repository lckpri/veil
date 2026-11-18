"""Veil 网关：对客户端表现为一个 Anthropic Messages 兼容接口。

客户端（内部应用、Claude Code、Anthropic SDK）只需把 base_url 改成网关地址：
    ANTHROPIC_BASE_URL=http://127.0.0.1:8787
网关负责：识别并替换敏感信息 → 按策略决定走外部 API / 本地模型 / 拒绝 → 还原响应 → 写审计日志。

启动：.venv/bin/uvicorn veil.server:app --port 8787
"""
from __future__ import annotations

import hmac
import json
import os
import time
import uuid
from typing import Any, AsyncIterator, Dict

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import audit
from .config import load_policy, load_upstream
from .gateway import Pipeline, StreamTransformer, preview, restore_response

app = FastAPI(title="Veil", version="0.1")
POLICY = load_policy()
PIPE = Pipeline(POLICY)
UP = load_upstream()
GATEWAY_KEY = os.environ.get("VEIL_GATEWAY_KEY", "")  # 设置后，客户端必须带这个 key 才能用网关
PASS_HEADERS = ("anthropic-version", "anthropic-beta")


def _err(status: int, msg: str, typ: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"type": "error", "error": {"type": typ, "message": msg}}, status_code=status)


def _client_ok(req: Request) -> bool:
    if not GATEWAY_KEY:
        return True
    given = req.headers.get("x-api-key") or req.headers.get("authorization", "").removeprefix("Bearer ").strip()
    return hmac.compare_digest(given, GATEWAY_KEY)


def _target(local: bool):
    if local:
        return POLICY.local_endpoint.rstrip("/"), {}
    h = {"authorization": f"Bearer {UP.token}"} if UP.auth_mode == "bearer" else {"x-api-key": UP.token}
    return UP.base_url, h


async def _as_sse(msg: Dict[str, Any]) -> AsyncIterator[bytes]:
    """把一次性生成的回复包装成流式事件，兼容要求 stream=true 的客户端。"""
    text = msg["content"][0]["text"]
    head = {**msg, "content": []}
    evs = [("message_start", {"type": "message_start", "message": head}),
           ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
           ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
           ("content_block_stop", {"type": "content_block_stop", "index": 0}),
           ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": msg["usage"]}),
           ("message_stop", {"type": "message_stop"})]
    for ev, d in evs:
        yield f"event: {ev}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n".encode()


@app.get("/healthz")
async def healthz():
    return {"ok": True, "upstream": UP.base_url, "upstream_ready": UP.ready, "local": bool(POLICY.local_endpoint or POLICY.local_model_path),
            "local_ner": bool(POLICY.local_model_path and POLICY.local_ner), "generalize": POLICY.generalize,
            "dictionary_entries": len(POLICY.dictionary)}


@app.post("/v1/veil/preview")
async def veil_preview(req: Request):
    if not _client_ok(req):
        return _err(401, "invalid gateway key", "authentication_error")
    return preview(PIPE, await req.json())


@app.post("/v1/messages/count_tokens")
async def count_tokens(req: Request):
    if not _client_ok(req):
        return _err(401, "invalid gateway key", "authentication_error")
    body = await req.json()
    masked, _, dec = PIPE.prepare(body)
    if dec.action != "api":
        return _err(403, f"Veil 拦截：{dec.reason}", "permission_error")
    base, h = _target(False)
    h.update({k: v for k, v in req.headers.items() if k.lower() in PASS_HEADERS})
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{base}/v1/messages/count_tokens", json=masked, headers=h)
    return JSONResponse(r.json(), status_code=r.status_code)


@app.post("/v1/messages")
async def messages(req: Request):
    if not _client_ok(req):
        return _err(401, "invalid gateway key", "authentication_error")
    rid = uuid.uuid4().hex[:12]
    t0 = time.time()
    body: Dict[str, Any] = await req.json()
    masked, vault, dec = PIPE.prepare(body)
    rec = {"id": rid, "client": req.client.host if req.client else "", "user": req.headers.get("x-veil-user", ""),
           "model": body.get("model"), "action": dec.action, "reason": dec.reason,
           "entities": dec.entity_counts, "sources": dec.sources, "stream": bool(body.get("stream")),
           "generalized": dec.generalized,
           "content_check": (dec.content_check or {}).get("category") if dec.content_check and dec.content_check.get("violates") else None}

    if dec.action == "block":
        audit.write({**rec, "status": 403})
        return _err(403, f"Veil 拦截：{dec.reason}", "permission_error")

    local = dec.action == "local"
    if local and not POLICY.local_endpoint and POLICY.local_model_path:
        # 本机模型直接回答，数据完全不出本机
        from . import local_llm
        import asyncio

        data = await asyncio.get_running_loop().run_in_executor(None, local_llm.answer_locally, POLICY.local_model_path, body)
        audit.write({**rec, "status": 200, "local_model": os.path.basename(POLICY.local_model_path), "ms": int((time.time() - t0) * 1000)})
        if body.get("stream"):
            return StreamingResponse(_as_sse(data), media_type="text/event-stream")
        return JSONResponse(data)
    outbound = dict(body) if local else masked
    if local and POLICY.local_model:
        outbound["model"] = POLICY.local_model
    rec["outbound_sha256"] = audit.sha256(outbound)
    base, h = _target(local)
    h.update({k: v for k, v in req.headers.items() if k.lower() in PASS_HEADERS})
    h.setdefault("anthropic-version", "2023-06-01")

    if not outbound.get("stream"):
        async with httpx.AsyncClient(timeout=600) as c:
            r = await c.post(f"{base}/v1/messages", json=outbound, headers=h)
        audit.write({**rec, "status": r.status_code, "ms": int((time.time() - t0) * 1000)})
        try:
            data = r.json()
        except Exception:
            return _err(502, f"上游返回非 JSON：{r.text[:200]}", "api_error")
        if r.status_code == 200 and not local:
            data = restore_response(data, vault)
        return JSONResponse(data, status_code=r.status_code)

    async def gen() -> AsyncIterator[bytes]:
        tx = StreamTransformer(vault if not local else type(vault)())
        status = 0
        async with httpx.AsyncClient(timeout=None) as c:
            async with c.stream("POST", f"{base}/v1/messages", json=outbound, headers=h) as r:
                status = r.status_code
                if status != 200:
                    yield await r.aread()
                else:
                    event = "message"
                    async for line in r.aiter_lines():
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:"):
                            try:
                                data = json.loads(line[5:].strip())
                            except json.JSONDecodeError:
                                yield (line + "\n\n").encode()
                                continue
                            for ev, d in tx.handle(event, data):
                                yield f"event: {ev}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n".encode()
        audit.write({**rec, "status": status, "ms": int((time.time() - t0) * 1000)})

    return StreamingResponse(gen(), media_type="text/event-stream")
