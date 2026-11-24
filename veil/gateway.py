"""请求和响应的改写逻辑，不依赖 Web 框架，方便测试和评测直接调用。

Anthropic Messages 格式里，需要处理的文本出现在：
- system（字符串或 text 块列表）
- messages[].content（字符串或块列表）：text 块、tool_use.input 的所有字符串、tool_result.content
thinking / redacted_thinking 块带签名，原样透传、不改动（它们本来就是模型基于脱敏内容生成的）。
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .config import Policy
from .detect import Detector
from .mask import (DEFAULT_TOOL_POLICY, SYSTEM_NOTE, Masker, StreamRestorer, ToolRestorePolicy, Vault, restore,
                   restore_tool_args_json, restore_tool_value)

BINARY_TYPES = {"image", "document"}


@dataclass
class Decision:
    action: str  # api | local | block
    reason: str = ""
    entity_counts: Dict[str, int] = field(default_factory=dict)
    sources: Dict[str, int] = field(default_factory=dict)
    generalized: bool = False
    content_check: Optional[Dict[str, Any]] = None
    warning: str = ""


# ---------- 遍历 ----------

def _walk_strings(obj: Any, fn: Callable[[str], str]) -> Any:
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, list):
        return [_walk_strings(x, fn) for x in obj]
    if isinstance(obj, dict):
        return {k: _walk_strings(v, fn) for k, v in obj.items()}
    return obj


def _map_content(content: Any, fn: Callable[[str], str], binary: List[str]) -> Any:
    if isinstance(content, str):
        return fn(content)
    if not isinstance(content, list):
        return content
    out = []
    for b in content:
        if not isinstance(b, dict):
            out.append(b)
            continue
        t = b.get("type")
        b = dict(b)
        if t == "text":
            b["text"] = fn(b.get("text", ""))
        elif t == "tool_use":
            b["input"] = _walk_strings(b.get("input", {}), fn)
        elif t == "tool_result":
            b["content"] = _map_content(b.get("content", ""), fn, binary)
        elif t in BINARY_TYPES:
            binary.append(t)
        out.append(b)
    return out


def _map_request(body: Dict[str, Any], fn: Callable[[str], str], binary: List[str]) -> Dict[str, Any]:
    body = copy.deepcopy(body)
    if "system" in body:
        body["system"] = _map_content(body["system"], fn, binary)
    body["messages"] = [
        {**m, "content": _map_content(m.get("content", ""), fn, binary)} for m in body.get("messages", [])
    ]
    return body


def user_texts(body: Dict[str, Any]) -> str:
    """内容检查只看用户这一侧新带进来的内容：system 和用户消息（含工具结果），不看模型自己之前的回复。"""
    parts: List[str] = []
    probe = {"system": body.get("system", ""), "messages": [m for m in body.get("messages", []) if m.get("role") == "user"]}
    _map_request(probe, lambda s: parts.append(s) or s, [])
    return "\n".join(p for p in parts if p)


def request_texts(body: Dict[str, Any]) -> List[str]:
    texts: List[str] = []
    _map_request(body, lambda s: texts.append(s) or s, [])
    return texts


class AnthropicFormat:
    """Anthropic Messages 格式：请求里有哪些文本、怎么替换、提示说明加在哪。"""
    name = "anthropic"

    @staticmethod
    def map_request(body, fn, binary):
        return _map_request(body, fn, binary)

    @staticmethod
    def user_texts(body):
        return user_texts(body)

    @staticmethod
    def add_note(body):
        body["system"] = _prepend_note(body.get("system"))
        return body

    @staticmethod
    def map_user_messages(body, fn):
        body = dict(body)
        body["messages"] = [{**m, "content": _map_content(m.get("content", ""), fn, [])} if m.get("role") == "user" else m
                            for m in body.get("messages", [])]
        return body


# ---------- 请求 ----------

class Pipeline:
    def __init__(self, policy: Policy):
        self.policy = policy
        self.detector = Detector(policy.dictionary)
        extra = None
        if policy.local_model_path and policy.local_ner:
            from . import local_llm
            extra = lambda t: local_llm.ner(policy.local_model_path, t, policy.local_ner_mode)
        self.masker = Masker(self.detector, policy.mask_types, extra)

    def prepare(self, body: Dict[str, Any], fmt=AnthropicFormat):
        """返回 (出网请求体, vault, decision)。action != api 时出网请求体为 None。
        fmt：请求格式适配器（AnthropicFormat 或 openai_fmt.OpenAIFormat）。"""
        texts: List[str] = []
        fmt.map_request(body, lambda s: texts.append(s) or s, [])
        joined = "\n".join(texts)
        vault = Vault()
        vault.reserve_from(texts)  # 原文里本来就写着 "[PERSON_1]" 的，新占位符换个编号，避免还原时张冠李戴
        overflow_note, use_extra = "", True
        if self.masker.extra_detect and self.policy.local_ner_max_new_chars:
            from . import local_llm
            new_chars = sum(len(t) for t in texts if t and not local_llm.ner_cached(self.policy.local_model_path, t, self.policy.local_ner_mode))
            if new_chars > self.policy.local_ner_max_new_chars:
                if self.policy.local_ner_overflow != "rules":
                    return None, vault, Decision("block", reason=(
                        f"新文本 {new_chars} 字，超过本机模型单次识别上限 {self.policy.local_ner_max_new_chars} 字，已拦截；"
                        "请分段发送，或调整 local_ner_max_new_chars"))
                overflow_note = f"新文本 {new_chars} 字超过本机识别上限，本次只用规则识别"
                use_extra = False
        try:
            spans = self.masker.collect(texts, vault, use_extra)
        except Exception as e:  # 本地识别出错：宁可拒绝也不降级放行
            return None, vault, Decision("block", reason=f"敏感信息识别失败（{type(e).__name__}），已拦截")
        counts: Dict[str, int] = {}
        sources: Dict[str, int] = {}
        for sp in spans:
            counts[sp.type] = counts.get(sp.type, 0) + 1
            sources[sp.source] = sources.get(sp.source, 0) + 1
        dec = Decision("api", entity_counts=counts, sources=sources)
        if overflow_note:
            dec.warning = overflow_note

        hit = [m for m in self.policy.local_only_markers if m.lower() in joined.lower()]
        binary: List[str] = []
        masked = fmt.map_request(body, lambda s: self.masker.apply(s, vault), binary)
        content = None
        if not hit and self.policy.sensitive_content and self.policy.local_model_path:
            # 看脱敏后的文字：标识符已经换成占位符，模型只需判断"内容"本身，不会因为出现姓名、证件号就误拦
            from . import local_llm
            content = local_llm.classify_content(self.policy.local_model_path, self.policy.sensitive_content,
                                                fmt.user_texts(masked), self.policy.sensitive_method)
            dec.content_check = content
        if hit:
            dec.action, dec.reason = "local", f"含密级标记：{', '.join(hit)}"
        elif content and (content.get("violates") or (content.get("uncertain") and self.policy.sensitive_uncertain != "warn")):
            act = self.policy.sensitive_action if content.get("violates") else self.policy.sensitive_uncertain
            dec.action = "block" if act == "block" else "local"
            kind = "含不得出网的内容" if content.get("violates") else "可能含不得出网的内容"
            dec.reason = f"{kind}（{content.get('category') or '敏感内容'}）：{content.get('reason', '')}"
        elif content and content.get("uncertain"):
            dec.warning = f"可能含不得出网的内容（{content.get('category')}），已放行并记录"
        elif len(vault.to_ph) > self.policy.max_entities_for_api:
            dec.action, dec.reason = "local", f"敏感实体 {len(vault.to_ph)} 个，超过上限 {self.policy.max_entities_for_api}"
        elif binary and self.policy.binary_content != "allow":
            dec.action, dec.reason = "block", f"含无法检查的二进制内容：{', '.join(sorted(set(binary)))}"
        if dec.action == "local" and not (self.policy.local_endpoint or self.policy.local_model_path):
            dec.action = "block"
            dec.reason += "；未配置本地模型"
        if dec.action != "api":
            return None, vault, dec

        if self.policy.local_model_path and self.policy.generalize != "off":
            masked = self._generalize(masked, fmt)
            dec.generalized = True
        if vault.to_ph:
            masked = fmt.add_note(masked)
        return masked, vault, dec

    def _generalize(self, body: Dict[str, Any], fmt=AnthropicFormat) -> Dict[str, Any]:
        """把可能让人认出被遮实体的上下文改写得笼统一些。只改用户输入，不改模型自己之前的回复。"""
        from . import local_llm

        mode = self.policy.generalize
        need = (lambda s: len(s) > 40) if mode == "always" else (lambda s: "[ORG_" in s or "[CUSTOMER_" in s)
        fn = lambda s: local_llm.generalize(self.policy.local_model_path, s) if need(s) else s
        return fmt.map_user_messages(body, fn)


def _prepend_note(system: Any) -> Any:
    if not system:
        return SYSTEM_NOTE
    if isinstance(system, str):
        return SYSTEM_NOTE + "\n\n" + system
    return [{"type": "text", "text": SYSTEM_NOTE}] + list(system)


# ---------- 响应 ----------

def restore_response(body: Dict[str, Any], vault: Vault, tool_policy: ToolRestorePolicy = DEFAULT_TOOL_POLICY) -> Dict[str, Any]:
    if not vault.to_real:
        return body
    body = copy.deepcopy(body)
    for b in body.get("content", []) or []:
        if b.get("type") == "text":
            b["text"] = restore(b.get("text", ""), vault)
        elif b.get("type") == "tool_use":
            name = b.get("name", "")
            b["input"] = _walk_strings(b.get("input", {}), lambda s: restore_tool_value(s, vault, name, tool_policy))
    return body


class StreamTransformer:
    """逐个 SSE 事件改写。返回要发给客户端的事件列表 [(event_name, data_dict)]。"""

    def __init__(self, vault: Vault, tool_policy: ToolRestorePolicy = DEFAULT_TOOL_POLICY):
        self.vault = vault
        self.tool_policy = tool_policy
        self.restorers: Dict[int, StreamRestorer] = {}
        self.kinds: Dict[int, str] = {}
        self.tool_buf: Dict[int, List[str]] = {}  # 工具参数先攒齐，结束时按安全规则还原后一次发出
        self.tool_name: Dict[int, str] = {}

    def handle(self, event: str, data: Dict[str, Any]) -> List[tuple]:
        if not self.vault.to_real:
            return [(event, data)]
        t = data.get("type")
        if t == "content_block_start":
            idx = data["index"]
            kind = data.get("content_block", {}).get("type", "")
            self.kinds[idx] = kind
            if kind == "text":
                self.restorers[idx] = StreamRestorer(self.vault)
            elif kind == "tool_use":
                self.tool_buf[idx] = []
                self.tool_name[idx] = data.get("content_block", {}).get("name", "")
            return [(event, data)]
        if t == "content_block_delta":
            idx = data["index"]
            d = data.get("delta", {})
            if idx in self.tool_buf and d.get("type") == "input_json_delta":
                self.tool_buf[idx].append(d.get("partial_json", ""))
                return []
            r = self.restorers.get(idx)
            if r is None:
                return [(event, data)]
            key = "text" if d.get("type") == "text_delta" else "partial_json" if d.get("type") == "input_json_delta" else None
            if key is None:
                return [(event, data)]
            out = r.feed(d.get(key, ""))
            if not out:
                return []
            return [(event, {**data, "delta": {**d, key: out}})]
        if t == "content_block_stop":
            idx = data["index"]
            r = self.restorers.pop(idx, None)
            events = []
            if idx in self.tool_buf:
                full = "".join(self.tool_buf.pop(idx))
                out = restore_tool_args_json(full, self.vault, self.tool_name.pop(idx, ""), self.tool_policy) if full else full
                events.append(("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                       "delta": {"type": "input_json_delta", "partial_json": out}}))
            if r is not None:
                rest = r.flush()
                if rest:
                    kind = self.kinds.get(idx)
                    delta = {"type": "text_delta", "text": rest} if kind == "text" else {"type": "input_json_delta", "partial_json": rest}
                    events.append(("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": delta}))
            events.append((event, data))
            return events
        return [(event, data)]


def preview(pipeline: Pipeline, body: Dict[str, Any], fmt=AnthropicFormat) -> Dict[str, Any]:
    """给合规人员看：这次请求出网时长什么样。不调用上游。"""
    masked, vault, dec = pipeline.prepare(body, fmt)
    return {
        "action": dec.action,
        "reason": dec.reason,
        "entity_counts": dec.entity_counts,
        "outbound": masked,
        "mapping_preview": {f"[{k}]": f"<{vault.types[v]} 长度{len(v)}>" for k, v in vault.to_real.items()},
    }
