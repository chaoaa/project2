"""Trace 采集：把 TargetOutput 中的 trace 字段抽取为可存储的 JSON 字符串。

【Trace 是什么】
Trace = 被测系统执行过程的"轨迹记录"，包括：
- 检索召回的 contexts
- 引用的 citations
- Agent 调用的工具名 / 参数 / 结果
- 答案 / 意图 / 置信度 / 是否拒答
- 耗时 / 是否成功

【为什么单独有这个模块】
1. 集中管理 trace 字段的序列化逻辑（dict → JSON 字符串）
2. 数据库存的是 JSON 字符串（SQLite 不原生支持 JSON 列）
3. 未来如果接入链路追踪平台（Langfuse / OpenLLMetry），只改这里
"""
from __future__ import annotations

from typing import Any, Dict

from app.evaluators.base import TargetOutput
from app.utils.json_utils import safe_dumps


def serialize_trace(target: TargetOutput) -> Dict[str, str]:
    """把 TargetOutput 中需要持久化的字段序列化为 JSON 字符串。

    返回的 key 与 EvalResult 字段一一对应，可直接 **解包：
        result = EvalResult(run_id=..., **serialize_trace(target))
    """
    return {
        "target_answer": target.answer or "",
        # 列表/字典字段统一转 JSON 字符串
        "target_citations": safe_dumps(target.citations or [], default="[]"),
        "target_contexts": safe_dumps(target.contexts or [], default="[]"),
        "target_intent": target.intent or "",
        "target_tool_name": target.tool_name or "",
        "target_tool_args": safe_dumps(target.tool_args or {}, default="{}"),
        "target_tool_result": safe_dumps(target.tool_result or {}, default="{}"),
        "target_confidence": target.confidence or "",
    }


def build_trace_summary(target: TargetOutput) -> Dict[str, Any]:
    """构建用于报告 / UI 的精简 trace 摘要（不含原文，只有统计）。"""
    return {
        "answer_length": len(target.answer or ""),
        "citation_count": len(target.citations or []),
        "context_count": len(target.contexts or []),
        "tool_name": target.tool_name,
        "intent": target.intent,
        "refused": target.refused,
        "latency_ms": round(target.latency_ms, 2),
        "success": target.success,
    }
