"""OpenAI Chat Completions 兼容格式（国内多数模型 API 用这个格式）。

请求里需要处理的文本：
- messages[].content：字符串，或 [{type:text,text}, {type:image_url,...}] 列表
- assistant 消息的 tool_calls[].function.arguments：JSON 字符串，解析后逐个字段替换再序列化
- 旧式 function_call.arguments 同上
- tool / function 角色消息的 content（工具返回结果）
响应里需要还原的：choices[].message.content、tool_calls[].function.arguments；流式时对应 delta。
"""
from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, List

from .mask import (DEFAULT_TOOL_POLICY, SYSTEM_NOTE, StreamRestorer, ToolRestorePolicy, Vault, restore,
                   restore_tool_args_json)

BINARY_PARTS = {"image_url", "input_image", "image", "input_audio", "file", "input_file"}
USER_ROLES = {"system", "developer", "user", "tool", "function"}


def _walk(obj: Any, fn: Callable[[str], str]) -> Any:
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, list):
        return [_walk(x, fn) for x in obj]
    if isinstance(obj, dict):
        return {k: _walk(v, fn) for k, v in obj.items()}
    return obj


def _map_args(args: Any, fn: Callable[[str], str]) -> Any:
    """工具参数是 JSON 字符串：先解析，只替换字符串值，再序列化，保证替换后仍是合法 JSON。"""
    if not isinstance(args, str):
        return _walk(args, fn)
    try:
        parsed = json.loads(args)
    except (json.JSONDecodeError, ValueError):
        return fn(args)
    return json.dumps(_walk(parsed, fn), ensure_ascii=False)


def _map_content(content: Any, fn: Callable[[str], str], binary: List[str]) -> Any:
    if isinstance(content, str):
        return fn(content)
    if not isinstance(content, list):
        return content
    out = []
    for p in content:
        if not isinstance(p, dict):
            out.append(fn(p) if isinstance(p, str) else p)
            continue
        p = dict(p)
        t = p.get("type")
        if t in ("text", "input_text", "output_text"):
            p["text"] = fn(p.get("text", ""))
        elif t in BINARY_PARTS:
            binary.append(t)
        out.append(p)
    return out


class OpenAIFormat:
    name = "openai"

    @staticmethod
    def map_request(body: Dict[str, Any], fn: Callable[[str], str], binary: List[str]) -> Dict[str, Any]:
        body = copy.deepcopy(body)
        msgs = []
        for m in body.get("messages", []):
            m = dict(m)
            if "content" in m:
                m["content"] = _map_content(m.get("content"), fn, binary)
            if m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    tc = copy.deepcopy(tc)
                    if isinstance(tc.get("function"), dict) and "arguments" in tc["function"]:
                        tc["function"]["arguments"] = _map_args(tc["function"]["arguments"], fn)
                    calls.append(tc)
                m["tool_calls"] = calls
            if isinstance(m.get("function_call"), dict) and "arguments" in m["function_call"]:
                m["function_call"]["arguments"] = _map_args(m["function_call"]["arguments"], fn)
            msgs.append(m)
        body["messages"] = msgs
        return body

    @staticmethod
    def user_texts(body: Dict[str, Any]) -> str:
        parts: List[str] = []
        probe = {"messages": [m for m in body.get("messages", []) if m.get("role") in USER_ROLES]}
        OpenAIFormat.map_request(probe, lambda s: parts.append(s) or s, [])
        return "\n".join(p for p in parts if p)

    @staticmethod
    def add_note(body: Dict[str, Any]) -> Dict[str, Any]:
        body["messages"] = [{"role": "system", "content": SYSTEM_NOTE}] + list(body.get("messages", []))
        return body

    @staticmethod
    def map_user_messages(body: Dict[str, Any], fn: Callable[[str], str]) -> Dict[str, Any]:
        body = dict(body)
        body["messages"] = [{**m, "content": _map_content(m.get("content"), fn, [])} if m.get("role") == "user" else m
                            for m in body.get("messages", [])]
        return body


# ---------- 响应 ----------

def restore_chat_response(body: Dict[str, Any], vault: Vault, tool_policy: ToolRestorePolicy = DEFAULT_TOOL_POLICY) -> Dict[str, Any]:
    if not vault.to_real:
        return body
    body = copy.deepcopy(body)
    for ch in body.get("choices", []) or []:
        msg = ch.get("message") or {}
        if isinstance(msg.get("content"), str):
            msg["content"] = restore(msg["content"], vault)
        elif isinstance(msg.get("content"), list):
            msg["content"] = _walk(msg["content"], lambda s: restore(s, vault))
        for tc in msg.get("tool_calls") or []:
            fnc = tc.get("function") or {}
            if isinstance(fnc.get("arguments"), str):
                fnc["arguments"] = restore_tool_args_json(fnc["arguments"], vault, fnc.get("name", ""), tool_policy)
        fc = msg.get("function_call")
        if isinstance(fc, dict) and isinstance(fc.get("arguments"), str):
            fc["arguments"] = restore_tool_args_json(fc["arguments"], vault, fc.get("name", ""), tool_policy)
        if isinstance(msg.get("reasoning_content"), str):
            msg["reasoning_content"] = restore(msg["reasoning_content"], vault)
    return body


class ChatStreamTransformer:
    """逐个流式分片还原。占位符可能被切在两个分片之间，所以每个文本流各用一个 StreamRestorer 扣住尾巴。
    一个 choice 结束（finish_reason 出现）时，先把扣住的内容补发出去，再发结束分片。"""

    def __init__(self, vault: Vault, tool_policy: ToolRestorePolicy = DEFAULT_TOOL_POLICY):
        self.vault = vault
        self.tool_policy = tool_policy
        self.text: Dict[tuple, StreamRestorer] = {}
        self.args: Dict[tuple, list] = {}   # 工具参数攒齐后按安全规则还原，结束时一次发出
        self.names: Dict[tuple, str] = {}

    def _r(self, table, key, json_mode):
        if key not in table:
            table[key] = StreamRestorer(self.vault, json_mode=json_mode)
        return table[key]

    def handle(self, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.vault.to_real:
            return [chunk]
        out: List[Dict[str, Any]] = []
        chunk = copy.deepcopy(chunk)
        for ch in chunk.get("choices", []) or []:
            i = ch.get("index", 0)
            d = ch.get("delta") or {}
            for field in ("content", "reasoning_content"):
                if isinstance(d.get(field), str):
                    d[field] = self._r(self.text, (i, field), False).feed(d[field])
            for tc in d.get("tool_calls") or []:
                fnc = tc.get("function") or {}
                k = (i, tc.get("index", 0))
                if fnc.get("name"):
                    self.names[k] = fnc["name"]
                if isinstance(fnc.get("arguments"), str):
                    self.args.setdefault(k, []).append(fnc["arguments"])
                    fnc["arguments"] = ""
            if ch.get("finish_reason"):
                flush = self.flush_choice(i, chunk)
                if flush:
                    out.append(flush)
        out.append(chunk)
        return out

    def flush_choice(self, i: int, template: Dict[str, Any]):
        delta: Dict[str, Any] = {}
        for (ci, field), r in list(self.text.items()):
            if ci == i:
                rest = r.flush()
                if rest:
                    delta[field] = rest
                del self.text[(ci, field)]
        calls = []
        for (ci, ti), parts in list(self.args.items()):
            if ci == i:
                full = "".join(parts)
                if full:
                    out = restore_tool_args_json(full, self.vault, self.names.get((ci, ti), ""), self.tool_policy)
                    calls.append({"index": ti, "function": {"arguments": out}})
                del self.args[(ci, ti)]
        if calls:
            delta["tool_calls"] = calls
        if not delta:
            return None
        base = {k: v for k, v in template.items() if k != "choices"}
        return {**base, "choices": [{"index": i, "delta": delta, "finish_reason": None}]}

    def flush_all(self, template: Dict[str, Any]) -> List[Dict[str, Any]]:
        idx = sorted({k[0] for k in list(self.text) + list(self.args)})
        return [c for c in (self.flush_choice(i, template) for i in idx) if c]


def anthropic_to_chat(msg: Dict[str, Any], model: str) -> Dict[str, Any]:
    """本机模型的回答（Anthropic 格式）转成 chat.completion。"""
    text = "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text")
    u = msg.get("usage", {})
    return {"id": "chatcmpl-veil-local", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": u.get("input_tokens", 0), "completion_tokens": u.get("output_tokens", 0),
                      "total_tokens": u.get("input_tokens", 0) + u.get("output_tokens", 0)}}
