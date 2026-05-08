"""JSON 序列化与容错解析工具。

【为什么需要专门的 json_utils】
1. SQLite 不支持原生 JSON 列，所以我们把 list/dict 序列化成字符串存数据库；
   读出来时再反序列化。这两个操作要"绝不抛异常"。
2. LLM 返回的 JSON 经常带 ```json ... ``` 代码块包裹，需要专门提取。
3. 上游字段可能是 None / dict / str 任意一种，需要兼容。
"""
from __future__ import annotations

import json
import re
from typing import Any


def safe_dumps(obj: Any, default: str = "{}") -> str:
    """安全 JSON 序列化，失败返回 default。

    ensure_ascii=False：保留中文字符（不转义成 \\uXXXX）
    default=str：遇到无法序列化的对象（如 datetime）时强转字符串
    """
    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        # 极少数情况会失败（例如对象内部循环引用），这时返回兜底值
        return default


def safe_loads(text: Any, default: Any = None):
    """安全 JSON 反序列化。

    设计成"任意输入都不抛异常"：
    - text=None：直接返回 default
    - text 已是 dict/list/数值类型：原样返回（容错前端可能不解析）
    - text 是字符串：尝试 json.loads，失败返回 default
    """
    if text is None:
        return default
    # 已经是 Python 对象的情况，避免重复 dumps→loads 浪费性能
    if isinstance(text, (dict, list, int, float, bool)):
        return text
    if not isinstance(text, str):
        return default
    text = text.strip()
    if not text:
        return default
    try:
        return json.loads(text)
    except Exception:
        return default


def extract_json_block(text: str) -> Any:
    """从 LLM 输出中提取 JSON 代码块（兜底解析）。

    LLM 即使被要求"只输出 JSON"，仍可能返回类似：
        ```json
        {"score": 0.8}
        ```
        或者带前缀文字 "好的，根据评估：{...}"

    本函数按以下顺序尝试解析：
    1. ```json ... ``` 代码块
    2. ```...``` 代码块（无语言标识）
    3. 第一个 { 到最后一个 } 之间的内容
    4. 直接 json.loads（万一是干净 JSON）

    返回 dict / list 或 None（都失败）。
    """
    if not text:
        return None

    # 1. ```json ... ``` 块。re.DOTALL 让 . 匹配换行
    m = re.search(r"```json\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass  # 解析失败，继续下一种策略

    # 2. ```...``` 块（不带语言标识）
    m = re.search(r"```\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass

    # 3. 第一个 { 到最后一个 }，处理 LLM 加了开场白的情况
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        try:
            return json.loads(text[first : last + 1])
        except Exception:
            pass

    # 4. 最后一搏：万一整个就是干净 JSON
    try:
        return json.loads(text)
    except Exception:
        return None
