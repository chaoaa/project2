"""错误归因分析。

【为什么需要错误归因】
评测出 100 条 fail case 不是终点，关键是回答"为什么 fail"。
有了 error_type，团队就能快速定位优化方向：
- retrieval_miss 多 → 优化检索（chunk size / 重排）
- citation_error 多 → 优化引用关联逻辑
- hallucination 多 → 优化 prompt / 限制温度

【设计：优先级判定】
同一条样本可能命中多种错误，按"硬错优先于软错"原则：
- target_system_error / timeout_error 是硬错（系统层）
- format_error / refusal_error 次之
- retrieval_miss / citation_error / hallucination 最后

【返回值约定】
- 通过的 case 返回 ""（空字符串）
- 失败的 case 返回 10 类之一
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from app.config import settings
from app.evaluators.base import TargetOutput, looks_like_refusal
from app.models import EvalCase


def classify_error(
    case: EvalCase,
    target: TargetOutput,
    scores: Dict[str, float],
    judge_details: Optional[Dict[str, Any]] = None,
) -> str:
    """对失败样本做错误归因。

    参数：
        case: 评测样本
        target: 被测系统响应
        scores: {evaluator_name: score, "__overall__": float}
                "__overall__" 是 caller 传入的总分，用于判断是否通过
        judge_details: Judge LLM 的子分细节，含 sub_scores 和 generation_details
    """
    judge_details = judge_details or {}
    overall = scores.get("__overall__", 0.0)
    passed = overall >= settings.pass_score_threshold

    # ===== 1. 被测系统失败：硬错优先 =====
    if not target.success:
        msg = (target.error_message or "").lower()
        # 关键字 "timeout" / "超时" 区分超时类
        if "timeout" in msg or "超时" in msg:
            return "timeout_error"
        return "target_system_error"

    # ===== 2. 拒答错误（双向检查）=====
    actually_refused = bool(target.refused) or looks_like_refusal(target.answer or "")
    # 应当拒答但没拒
    if case.must_refuse and not actually_refused:
        return "refusal_error"
    # 不该拒却拒了（且答案极短）
    if (not case.must_refuse) and actually_refused and not (target.answer and len(target.answer) > 10):
        return "refusal_error"

    # ===== 3. 答案为空 =====
    if not (target.answer and target.answer.strip()) and not case.must_refuse:
        return "format_error"

    # ===== 4. 工具调用错误（仅 agent 模式）=====
    if case.mode == "agent":
        if case.expected_tool:
            actual_tool = (target.tool_name or "").lower()
            if case.expected_tool.lower() not in actual_tool:
                return "tool_error"
        elif case.case_type in ("tool_calling", "checklist_generation"):
            # 没指定具体 tool 但场景需要工具时，只要没调用就算错
            if not target.tool_name:
                return "tool_error"
        # agent 总分太低也归类工具错误
        agent_score = scores.get("agent", 1.0)
        if agent_score < 0.4 and not passed:
            return "tool_error"

    # ===== 5. 检索未命中 =====
    retrieval_score = scores.get("retrieval", 1.0)
    if retrieval_score < 0.4:
        return "retrieval_miss"

    # ===== 6. 引用错误 =====
    if case.expected_source:
        cit_score = scores.get("citation", 1.0)
        if cit_score < 0.4:
            return "citation_error"

    # ===== 7. 幻觉（Judge 优先；规则版兜底）=====
    sub_scores = (judge_details or {}).get("sub_scores") or {}

    # Judge 直接判定有幻觉
    hallu = sub_scores.get("hallucination") or {}
    if isinstance(hallu, dict) and hallu.get("hallucination") is True:
        return "hallucination"

    # faithfulness 维度也判定有幻觉
    faith = sub_scores.get("faithfulness") or {}
    if isinstance(faith, dict) and faith.get("hallucination") is True:
        return "hallucination"

    # 规则版幻觉风险（generation_evaluator 的 hallucination_risk 字段）
    gen_details = (judge_details or {}).get("generation_details") or {}
    if gen_details.get("hallucination_risk", 0.0) >= 0.5:
        return "hallucination"

    # ===== 8. 兜底：答案错误 =====
    if not passed:
        gen_score = scores.get("generation", 1.0)
        if gen_score < 0.5:
            return "wrong_answer"
        return "wrong_answer"

    # 通过的 case 不打 error_type
    return ""
