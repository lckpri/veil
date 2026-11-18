"""数据不动，代码出去：表格分析任务的隐私模式。

发给 API 的只有：列名、列类型、每列的统计特征（不含任何真实取值）、用户的问题。
API 写出 pandas 代码，代码在本地子进程里对真实数据执行，结果只在本地显示，不回传 API。

注意：子进程执行前会做静态检查（只允许 pandas/numpy 等库，禁止文件、网络、系统调用），
但这不是安全沙箱。生产环境应放进无网络的容器里执行。

用法：.venv/bin/python -m veil.analyze data.csv "各分行逾期金额最高的 3 个客户经理是谁"
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import httpx
import pandas as pd

from .config import load_upstream

ALLOWED_IMPORTS = {"pandas", "numpy", "math", "statistics", "datetime", "re", "collections", "itertools"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
                "getattr", "setattr", "delattr", "breakpoint", "memoryview"}
BANNED_ATTRS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql", "to_json", "to_html", "to_clipboard",
                "read_csv", "read_excel", "read_sql", "read_html", "read_json", "read_pickle", "system", "popen"}


def schema_summary(df: pd.DataFrame) -> List[Dict]:
    """只描述结构，不带取值。类别列只给"不同值个数"，不给具体类别（类别本身可能是客户名）。"""
    cols = []
    for c in df.columns:
        s = df[c]
        info = {"name": str(c), "dtype": str(s.dtype), "nulls": int(s.isna().sum()), "distinct": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s):
            info["kind"] = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(s):
            info["kind"] = "datetime"
        else:
            info["kind"] = "text"
            info["avg_len"] = round(float(s.astype(str).str.len().mean()), 1)
        cols.append(info)
    return cols


def check_code(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                if n.split(".")[0] not in ALLOWED_IMPORTS:
                    raise ValueError(f"不允许导入 {n}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise ValueError(f"不允许使用 {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in BANNED_ATTRS:
                raise ValueError(f"不允许访问 .{node.attr}")


PROMPT = """You write pandas code for a data analyst. You will NOT see the data, only its schema.
A DataFrame named `df` is already loaded. Write Python code that answers the question and stores the
final answer in a variable named `result` (a DataFrame, Series, number or string). Use only pandas/numpy.
Do not read or write files, do not print. Reply with a single ```python code block.

Schema (no values shown, by design):
{schema}

Rows: {rows}

Question: {question}"""


def ask_for_code(df: pd.DataFrame, question: str, model: str = "") -> str:
    up = load_upstream()
    h = {"authorization": f"Bearer {up.token}"} if up.auth_mode == "bearer" else {"x-api-key": up.token}
    h["anthropic-version"] = "2023-06-01"
    prompt = PROMPT.format(schema=json.dumps(schema_summary(df), ensure_ascii=False, indent=1), rows=len(df), question=question)
    r = httpx.post(f"{up.base_url}/v1/messages", headers=h, timeout=120,
                   json={"model": model or up.default_model, "max_tokens": 2000,
                         "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    text = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


_RUNNER = """
import pickle, sys
import pandas as pd
df = pd.read_pickle(sys.argv[1])
ns = {"df": df, "pd": pd}
exec(compile(open(sys.argv[2]).read(), "<llm>", "exec"), ns)
r = ns.get("result")
print(r.to_string() if hasattr(r, "to_string") else r)
"""


def run_local(df: pd.DataFrame, code: str, timeout: int = 30) -> str:
    check_code(code)
    with tempfile.TemporaryDirectory() as d:
        dp, cp, rp = Path(d, "df.pkl"), Path(d, "code.py"), Path(d, "runner.py")
        df.to_pickle(dp)
        cp.write_text(code)
        rp.write_text(_RUNNER)
        p = subprocess.run([sys.executable, "-I", str(rp), str(dp), str(cp)], capture_output=True, text=True,
                           timeout=timeout, cwd=d)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-1500:])
    return p.stdout


def main(argv: List[str]) -> None:
    if len(argv) < 2:
        print(__doc__)
        return
    df = pd.read_csv(argv[0])
    code = ask_for_code(df, argv[1])
    print("=== API 写的代码（API 没有看到任何数据值）===\n" + code)
    print("\n=== 本地执行结果（不回传 API）===\n" + run_local(df, code))


if __name__ == "__main__":
    main(sys.argv[1:])
