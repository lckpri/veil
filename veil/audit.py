"""审计日志：每次调用一行 JSON。只记录类型计数、动作和出网内容的哈希，不记录任何真实值。

合规检查时，可以拿出网内容的 SHA-256 与上游厂商侧日志比对，证明出去的就是脱敏后的版本。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict

from .config import ROOT

_LOCK = threading.Lock()


def log_path() -> Path:
    return Path(os.environ.get("VEIL_AUDIT_LOG", ROOT / "logs" / "audit.jsonl"))


def sha256(obj: Any) -> str:
    data = obj if isinstance(obj, (bytes, bytearray)) else json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def write(record: Dict[str, Any]) -> None:
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record}
    p = log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with _LOCK, p.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
