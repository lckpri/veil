"""配置：策略文件 + 上游 API。

上游 API 优先级：环境变量 VEIL_UPSTREAM_URL / VEIL_UPSTREAM_KEY > ~/.claude/settings.json（如本机装有 Claude Code）。
不在代码里写任何密钥。
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
CLAUDE_SETTINGS = Path.home() / ".claude" / "settings.json"


@dataclass
class Policy:
    mask_types: List[str]
    local_only_markers: List[str] = field(default_factory=list)
    max_entities_for_api: int = 200
    binary_content: str = "block"
    local_endpoint: str = ""
    local_model: str = ""
    local_model_path: str = ""   # 本机 GGUF 模型文件；设置后启用本地识别 / 泛化 / 本地回答
    local_ner: bool = True       # 用本地模型补充识别人名、机构名
    local_ner_max_new_chars: int = 20000  # 一次请求里没识别过的新文字超过这个长度时，见下一项
    local_ner_overflow: str = "block"     # block = 拒绝并说明原因；rules = 只用规则（漏检会多一些，记入审计）
    local_ner_mode: str = "fast"  # fast（默认，单段约 2–3 秒）| thorough（召回略高，慢约 8 倍）
    generalize: str = "off"      # off | org（含机构占位符时改写上下文） | always
    sensitive_content: str = ""  # 用大白话写的"哪些内容不得出网"，由本机模型执行
    sensitive_action: str = "local"  # 违反上一条时：local（本机模型回答，没有本机模型则拒绝） | block
    sensitive_method: str = "cascade"  # cascade（快速检查 + 对疑似违规用思考模式复核）| fast | think
    sensitive_uncertain: str = "local"  # 模型认为处在边界上时：warn（放行，记日志并在响应头提示） | local | block
    dictionary: Dict[str, str] = field(default_factory=dict)
    tool_url_hosts: List[str] = field(default_factory=list)  # 允许把真实值还原进这些域名的网址
    tool_secret_pattern: str = ""  # 密码类占位符只还原进名字匹配这个正则的工具；留空用默认（login/auth/fill/type...）

    def tool_policy(self):
        from .mask import DEFAULT_TOOL_POLICY, ToolRestorePolicy
        return ToolRestorePolicy(tuple(self.tool_url_hosts), self.tool_secret_pattern or DEFAULT_TOOL_POLICY.secret_tools)


def load_policy(path: Optional[Path] = None) -> Policy:
    path = Path(path or os.environ.get("VEIL_POLICY", ROOT / "policy.yaml"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    dictionary: Dict[str, str] = {}
    dfile = raw.pop("dictionary_file", None)
    if dfile:
        dpath = (path.parent / dfile) if not Path(dfile).is_absolute() else Path(dfile)
        if dpath.exists():
            with dpath.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("text"):
                        dictionary[row["text"].strip()] = (row.get("type") or "CUSTOMER").strip()
    # YAML 会把裸写的 off / on 读成布尔值
    g = raw.get("generalize", "off")
    raw["generalize"] = "off" if g is False or g is None else ("org" if g is True else str(g))
    if raw["generalize"] not in ("off", "org", "always"):
        raise ValueError(f"policy.yaml: generalize 只能是 off / org / always，现在是 {g!r}")
    lp = raw.get("local_model_path") or ""
    if lp and not Path(lp).is_absolute():
        raw["local_model_path"] = str((path.parent / lp).resolve())
    if raw.get("local_model_path") and not Path(raw["local_model_path"]).exists():
        raw["local_model_path"] = ""  # 文件不在就不启用，不让网关起不来
    return Policy(dictionary=dictionary, **raw)


DEFAULT_MODEL = "gpt-6.3-astra"


@dataclass
class Upstream:
    base_url: str
    token: str = field(repr=False)
    auth_mode: str = "bearer"  # bearer | x-api-key
    default_model: str = DEFAULT_MODEL
    protocol: str = "anthropic"

    @property
    def ready(self) -> bool:
        return bool(self.base_url and self.token)


def load_openai_upstream() -> Upstream:
    """OpenAI 兼容上游（如自家的模型 API）：VEIL_OPENAI_URL（到 /v1 之前的部分）和 VEIL_OPENAI_KEY。
    没配置时退回到 Anthropic 上游的地址和密钥（很多中转同时支持两种格式）。"""
    url = os.environ.get("VEIL_OPENAI_URL")
    key = os.environ.get("VEIL_OPENAI_KEY")
    model = os.environ.get("VEIL_OPENAI_MODEL") or os.environ.get("VEIL_MODEL") or DEFAULT_MODEL
    if url or key:
        return Upstream((url or "https://api.openai.com").rstrip("/").removesuffix("/v1"), key or "", "bearer", model, protocol="openai")
    up = load_upstream()
    return Upstream(up.base_url, up.token, "bearer", model, protocol="openai")


def load_upstream() -> Upstream:
    env: Dict[str, str] = {}
    try:
        env = json.loads(CLAUDE_SETTINGS.read_text()).get("env", {})
    except Exception:
        pass
    model = os.environ.get("VEIL_MODEL") or DEFAULT_MODEL
    url = os.environ.get("VEIL_UPSTREAM_URL")
    key = os.environ.get("VEIL_UPSTREAM_KEY")
    if url or key:
        # 自定义地址只使用配套的密钥，不从其他服务借用凭据。
        return Upstream((url or "https://api.anthropic.com").rstrip("/"), key or "", "bearer", model)
    url = env.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
    token = env.get("ANTHROPIC_AUTH_TOKEN") or ""
    mode = "bearer"
    if not token:
        token = env.get("ANTHROPIC_API_KEY") or ""
        if not token and url.rstrip("/") == "https://api.anthropic.com":
            token = os.environ.get("ANTHROPIC_API_KEY") or ""
        mode = "x-api-key"
    return Upstream(url.rstrip("/"), token, mode, model)
