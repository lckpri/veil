"""Veil 网关：同时提供 Anthropic Messages（/v1/messages）和 OpenAI Chat Completions（/v1/chat/completions）兼容接口。

客户端只需把 base_url 改成网关地址：
    ANTHROPIC_BASE_URL=http://127.0.0.1:8787          # Anthropic SDK、Claude Code
    OPENAI_BASE_URL=http://127.0.0.1:8787/v1          # OpenAI SDK 和国内多数兼容 OpenAI 格式的应用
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
from .config import load_openai_upstream, load_policy, load_upstream
from .gateway import AnthropicFormat, Pipeline, StreamTransformer, preview, restore_response
from .openai_fmt import ChatStreamTransformer, OpenAIFormat, anthropic_to_chat, restore_chat_response

app = FastAPI(title="Veil", version="0.1")
POLICY = load_policy()
PIPE = Pipeline(POLICY)
UP = load_upstream()
OUP = load_openai_upstream()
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


async def _prepare(body, fmt=None):
    """识别和内容检查可能要几秒到几十秒（本机模型），放到线程池里跑，不阻塞其他请求和健康检查。
    本机模型同一时间只处理一个请求（local_llm 里有锁），其余请求排队。"""
    import asyncio

    return await asyncio.get_running_loop().run_in_executor(None, PIPE.prepare, body, fmt or AnthropicFormat)


def _oerr(status: int, msg: str, typ: str = "invalid_request_error", code: str = "") -> JSONResponse:
    return JSONResponse({"error": {"message": msg, "type": typ, "code": code or typ}}, status_code=status)


def _audit_rec(req: Request, body: Dict[str, Any], dec, fmt: str) -> Dict[str, Any]:
    cc = dec.content_check or {}
    return {"id": uuid.uuid4().hex[:12], "format": fmt, "client": req.client.host if req.client else "",
            "user": req.headers.get("x-veil-user", ""), "model": body.get("model"), "action": dec.action, "reason": dec.reason,
            "entities": dec.entity_counts, "sources": dec.sources, "stream": bool(body.get("stream")),
            "generalized": dec.generalized,
            "content_check": cc.get("category") if (cc.get("violates") or cc.get("uncertain")) else None,
            "warning": dec.warning or None}


@app.get("/v1/models")
async def models(req: Request):
    """透传上游的模型列表，方便客户端自动发现可用模型。"""
    if not _client_ok(req):
        return _oerr(401, "invalid gateway key", "authentication_error")
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.get(f"{OUP.base_url}/v1/models", headers={"authorization": f"Bearer {OUP.token}"})
    try:
        return JSONResponse(r.json(), status_code=r.status_code)
    except Exception:
        return _oerr(502, "上游没有返回模型列表", "api_error")


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    if not _client_ok(req):
        return _oerr(401, "invalid gateway key", "authentication_error")
    t0 = time.time()
    body: Dict[str, Any] = await req.json()
    masked, vault, dec = await _prepare(body, OpenAIFormat)
    rec = _audit_rec(req, body, dec, "openai")
    if dec.action == "block":
        audit.write({**rec, "status": 403})
        return _oerr(403, f"Veil 拦截：{dec.reason}", "permission_error", "veil_blocked")
    if dec.action == "local":
        if POLICY.local_model_path and not POLICY.local_endpoint:
            from . import local_llm
            import asyncio

            data = await asyncio.get_running_loop().run_in_executor(None, local_llm.answer_locally, POLICY.local_model_path,
                                                                    _chat_to_anthropic(body))
            out = anthropic_to_chat(data, os.path.basename(POLICY.local_model_path))
            audit.write({**rec, "status": 200, "local_model": os.path.basename(POLICY.local_model_path), "ms": int((time.time() - t0) * 1000)})
            if body.get("stream"):
                return StreamingResponse(_chat_as_sse(out), media_type="text/event-stream")
            return JSONResponse(out)
        audit.write({**rec, "status": 403})
        return _oerr(403, f"Veil 拦截：{dec.reason}（未配置本机模型）", "permission_error", "veil_blocked")

    rec["outbound_sha256"] = audit.sha256(masked)
    h = {"authorization": f"Bearer {OUP.token}"}
    url = f"{OUP.base_url}/v1/chat/completions"
    extra = {"x-veil-warning": "uncertain-content"} if dec.warning else {}

    if not masked.get("stream"):
        async with httpx.AsyncClient(timeout=600) as c:
            r = await c.post(url, json=masked, headers=h)
        audit.write({**rec, "status": r.status_code, "ms": int((time.time() - t0) * 1000), "withheld": vault.withheld or None})
        try:
            data = r.json()
        except Exception:
            return _oerr(502, f"上游返回非 JSON：{r.text[:200]}", "api_error")
        if r.status_code == 200:
            data = restore_chat_response(data, vault, POLICY.tool_policy())
        return JSONResponse(data, status_code=r.status_code, headers=extra)

    async def gen() -> AsyncIterator[bytes]:
        tx = ChatStreamTransformer(vault, POLICY.tool_policy())
        status, last = 0, {}
        async with httpx.AsyncClient(timeout=None) as c:
            async with c.stream("POST", url, json=masked, headers=h) as r:
                status = r.status_code
                if status != 200:
                    yield await r.aread()
                else:
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            for ch in tx.flush_all(last):
                                yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode()
                            yield b"data: [DONE]\n\n"
                            continue
                        try:
                            data = json.loads(payload)
                        except json.JSONDecodeError:
                            yield (line + "\n\n").encode()
                            continue
                        last = data
                        for ch in tx.handle(data):
                            yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode()
        audit.write({**rec, "status": status, "ms": int((time.time() - t0) * 1000), "withheld": vault.withheld or None})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=extra)


def _chat_to_anthropic(body: Dict[str, Any]) -> Dict[str, Any]:
    """本机模型回答用：只取文本，system 合并。"""
    sys_parts, msgs = [], []
    for m in body.get("messages", []):
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
        if m.get("role") in ("system", "developer"):
            sys_parts.append(c or "")
        elif m.get("role") in ("user", "assistant"):
            msgs.append({"role": m["role"], "content": c or ""})
        elif m.get("role") == "tool":
            msgs.append({"role": "user", "content": f"[工具结果] {c or ''}"})
    return {"system": "\n".join(sys_parts), "messages": msgs, "max_tokens": body.get("max_tokens") or body.get("max_completion_tokens") or 1024}


async def _chat_as_sse(out: Dict[str, Any]) -> AsyncIterator[bytes]:
    base = {k: v for k, v in out.items() if k not in ("choices", "usage")}
    base["object"] = "chat.completion.chunk"
    text = out["choices"][0]["message"]["content"]
    for d, fin in (({"role": "assistant", "content": text}, None), ({}, "stop")):
        yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': d, 'finish_reason': fin}]}, ensure_ascii=False)}\n\n".encode()
    yield b"data: [DONE]\n\n"


# ---------- 演示页（只在 VEIL_DEMO=1 时启用，生产环境不要开） ----------

DEMO = os.environ.get("VEIL_DEMO") == "1"
_DEMO_DIR = os.path.dirname(__file__)
_DEMO_PIPES: Dict[str, Pipeline] = {}


def _demo_pipe(domain: str, use_crm: bool, crm: list) -> Pipeline:
    """演示用：按所选行业套上对应的敏感内容说明；名单只用这条示例自带的（模拟从 CRM 导出）。"""
    import copy as _copy

    data = json.load(open(os.path.join(_DEMO_DIR, "demo_data.json"), encoding="utf-8"))
    pol = _copy.deepcopy(POLICY)
    dom = data["domains"].get(domain)
    pol.sensitive_content = dom["policy"] if dom else ""
    pol.dictionary = {k: v for k, v in crm} if use_crm else {}
    return Pipeline(pol)


@app.get("/demo")
async def demo_page():
    if not DEMO:
        return _oerr(404, "演示页未启用（设置 VEIL_DEMO=1）", "not_found")
    from fastapi.responses import HTMLResponse

    return HTMLResponse(open(os.path.join(_DEMO_DIR, "demo.html"), encoding="utf-8").read())


@app.get("/demo/data")
async def demo_data():
    if not DEMO:
        return _oerr(404, "演示页未启用", "not_found")
    return JSONResponse(json.load(open(os.path.join(_DEMO_DIR, "demo_data.json"), encoding="utf-8")))


@app.post("/demo/run")
async def demo_run(req: Request):
    """演示一次完整流程：脱敏 → 判断 → （可选）调用模型 → 还原。返回每一步，供页面展示。"""
    import asyncio

    if not DEMO:
        return _oerr(404, "演示页未启用", "not_found")
    if not _client_ok(req):
        return _oerr(401, "invalid gateway key", "authentication_error")
    p = await req.json()
    text, task = str(p.get("text", ""))[:20000], str(p.get("task", "")).strip()
    domain, call_model = p.get("domain", ""), bool(p.get("call_model"))
    pipe = _demo_pipe(domain, bool(p.get("use_crm", True)), p.get("crm") or [])
    content = f"{task}\n\n{text}" if task else text
    body = {"model": OUP.default_model, "max_tokens": 600, "messages": [{"role": "user", "content": content}]}
    t0 = time.time()
    masked, vault, dec = await asyncio.get_running_loop().run_in_executor(None, pipe.prepare, body, OpenAIFormat)
    t_check = time.time() - t0
    cc = dec.content_check or {}
    res = {"action": dec.action, "reason": dec.reason, "warning": dec.warning, "entities": dec.entity_counts,
           "sources": dec.sources, "content_check": {k: cc.get(k) for k in ("violates", "uncertain", "category", "reason", "evidence", "stage")} if cc else None,
           "outbound": masked["messages"][-1]["content"] if masked else None,
           "mapping": [{"ph": f"[{k}]", "type": vault.types.get(v, ""), "real": v} for k, v in vault.to_real.items()],
           "check_ms": int(t_check * 1000)}
    if call_model and dec.action == "api":
        t1 = time.time()
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(f"{OUP.base_url}/v1/chat/completions", json=masked, headers={"authorization": f"Bearer {OUP.token}"})
        try:
            data = r.json()
            raw = data["choices"][0]["message"]["content"]
            res["model_raw"] = raw
            res["model_restored"] = restore_chat_response(data, vault, POLICY.tool_policy())["choices"][0]["message"]["content"]
        except Exception:
            res["model_error"] = f"上游返回 {r.status_code}：{r.text[:200]}"
        res["model_ms"] = int((time.time() - t1) * 1000)
    elif call_model and dec.action == "local" and POLICY.local_model_path:
        from . import local_llm

        t1 = time.time()
        out = await asyncio.get_running_loop().run_in_executor(None, local_llm.answer_locally, POLICY.local_model_path,
                                                                {"messages": [{"role": "user", "content": content}], "max_tokens": 600})
        res["local_answer"] = out["content"][0]["text"]
        res["model_ms"] = int((time.time() - t1) * 1000)
    audit.write({"id": uuid.uuid4().hex[:12], "format": "demo", "action": dec.action, "entities": dec.entity_counts,
                 "content_check": cc.get("category") if cc.get("violates") or cc.get("uncertain") else None})
    return res


@app.get("/healthz")
async def healthz():
    return {"ok": True, "upstream": UP.base_url, "upstream_ready": UP.ready, "local": bool(POLICY.local_endpoint or POLICY.local_model_path),
            "local_ner": bool(POLICY.local_model_path and POLICY.local_ner), "generalize": POLICY.generalize,
            "dictionary_entries": len(POLICY.dictionary)}


@app.post("/v1/veil/preview")
async def veil_preview(req: Request):
    """给合规人员看：这次请求出网时长什么样。不调用上游。?format=openai 或请求里有 system/tool 角色时按 OpenAI 格式处理。"""
    import asyncio

    if not _client_ok(req):
        return _err(401, "invalid gateway key", "authentication_error")
    body = await req.json()
    msgs = body.get("messages", []) if isinstance(body, dict) else []
    is_openai = req.query_params.get("format") == "openai" or any(
        isinstance(m, dict) and (m.get("role") in ("system", "developer", "tool") or "tool_calls" in m) for m in msgs)
    fmt = OpenAIFormat if is_openai else AnthropicFormat
    return await asyncio.get_running_loop().run_in_executor(None, preview, PIPE, body, fmt)


@app.post("/v1/messages/count_tokens")
async def count_tokens(req: Request):
    if not _client_ok(req):
        return _err(401, "invalid gateway key", "authentication_error")
    body = await req.json()
    masked, _, dec = await _prepare(body)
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
    masked, vault, dec = await _prepare(body)
    rec = {"id": rid, "client": req.client.host if req.client else "", "user": req.headers.get("x-veil-user", ""),
           "model": body.get("model"), "action": dec.action, "reason": dec.reason,
           "entities": dec.entity_counts, "sources": dec.sources, "stream": bool(body.get("stream")),
           "generalized": dec.generalized,
           "content_check": (dec.content_check or {}).get("category") if dec.content_check and (dec.content_check.get("violates") or dec.content_check.get("uncertain")) else None,
           "warning": dec.warning or None}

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
        audit.write({**rec, "status": r.status_code, "ms": int((time.time() - t0) * 1000), "withheld": vault.withheld or None})
        try:
            data = r.json()
        except Exception:
            return _err(502, f"上游返回非 JSON：{r.text[:200]}", "api_error")
        if r.status_code == 200 and not local:
            data = restore_response(data, vault, POLICY.tool_policy())
        return JSONResponse(data, status_code=r.status_code)

    async def gen() -> AsyncIterator[bytes]:
        tx = StreamTransformer(vault if not local else type(vault)(), POLICY.tool_policy())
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
        audit.write({**rec, "status": status, "ms": int((time.time() - t0) * 1000), "withheld": vault.withheld or None})

    return StreamingResponse(gen(), media_type="text/event-stream")
