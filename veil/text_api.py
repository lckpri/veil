"""评测、样本生成和表格分析共用的非流式文本请求。网关本身仍按客户端协议转发。"""
from __future__ import annotations

import os

import httpx

from .config import Upstream, load_openai_upstream, load_upstream


def text_upstream(model: str = "") -> Upstream:
    """明确配置的上游优先。只有沿用旧的双协议中转时才根据模型名判断。"""
    if os.getenv("VEIL_OPENAI_URL") or os.getenv("VEIL_OPENAI_KEY"):
        return load_openai_upstream()
    if os.getenv("VEIL_UPSTREAM_URL") or os.getenv("VEIL_UPSTREAM_KEY"):
        return load_upstream()
    chat = load_openai_upstream()
    if (model or chat.default_model).lower().startswith("claude-"):
        return load_upstream()
    return chat


def post_text(up: Upstream, body: dict) -> httpx.Response:
    """接受项目内部的纯文本 Messages 请求。保留原请求，便于评测重试。"""
    if not up.ready:
        raise RuntimeError("请先配置上游地址和配套的 API 密钥")
    payload = dict(body)
    payload["model"] = body.get("model") or up.default_model
    if up.protocol == "anthropic":
        endpoint = "messages"
        headers = {"authorization": f"Bearer {up.token}"} if up.auth_mode == "bearer" else {"x-api-key": up.token}
        headers["anthropic-version"] = "2023-06-01"
    else:
        endpoint = "chat/completions"
        headers = {"authorization": f"Bearer {up.token}"}
        system = payload.pop("system", None)
        if system:
            payload["messages"] = [{"role": "system", "content": system}, *payload["messages"]]
    return httpx.post(f"{up.base_url}/v1/{endpoint}", json=payload, headers=headers, timeout=120)


def as_message(data: dict) -> dict:
    """将 Chat Completions 的文本回复转为已有评测还原器使用的格式。"""
    if "choices" not in data:
        return data
    text = data["choices"][0]["message"]["content"]
    if not isinstance(text, str):
        raise ValueError("上游未返回文本")
    return {"content": [{"type": "text", "text": text}]}
