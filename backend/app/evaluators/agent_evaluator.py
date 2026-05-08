"""Agent 工具调用评估。

【Agent 系统比 RAG 多哪些评测点】
1. intent_correct：意图分类对不对（"查 GPA" vs "查奖学金条件"）
2. tool_called：是否调用了工具
3. tool_name_correct：调用的工具名称是否正确
4. tool_args_reasonable：传给工具的参数是否合理
5. tool_result_valid：工具返回结果是否非空且无错误
6. task_completion：最终是否完成用户任务

【设计取舍】
- 仅 mode=agent 的样本严格评分；其它模式给中性分（不影响总分）
- expected_tool 留空时也能跑：基于 case_type 启发式判断
"""
from __future__ import annotations

from app.evaluators.base import (
    BaseEvaluator,
    EvaluatorResult,
    TargetOutput,
    looks_like_refusal,
)
from app.models import EvalCase
from app.utils.json_utils import safe_loads


# 意图与 case_type 的映射提示
# 项目1的意图分类可能命名为 "qa" / "tool_call" / "checklist" 等，
# 这里给每种 case_type 提供"可接受的意图关键词"
INTENT_MAP_HINTS = {
    "fact_qa": ["qa", "policy_qa", "rag_qa"],
    "condition_check": ["condition", "qa"],
    "multi_doc_reasoning": ["qa", "summary"],
    "refusal": ["refusal", "fallback"],
    "citation_check": ["qa"],
    "checklist_generation": ["checklist", "tool_call", "generate_checklist"],
    "tool_calling": ["tool_call"],
    "version_compare": ["compare", "qa"],
}


class AgentEvaluator(BaseEvaluator):
    name = "agent"

    def evaluate(self, case: EvalCase, target: TargetOutput) -> EvaluatorResult:
        details = {}

        # ====== 非 agent 模式：跳过严格评估 ======
        # 设计成"跳过"而非"不存在"，便于 metric_service 知道该指标可用
        if case.mode != "agent":
            return EvaluatorResult(
                name=self.name,
                score=1.0,           # 中性分
                passed=True,
                reason="非 agent 模式，跳过 Agent 评分",
                details={"skipped": True},
            )

        # ====== 1. intent_correct ======
        intent = (target.intent or "").lower()
        intent_hints = INTENT_MAP_HINTS.get(case.case_type, [])
        # 任一 hint 在 intent 中出现就算正确；hints 为空则不强制
        intent_correct = (not intent_hints) or any(h in intent for h in intent_hints)
        details["intent"] = target.intent
        details["case_type"] = case.case_type
        details["intent_correct"] = bool(intent_correct)

        # ====== 2. tool_called ======
        tool_called = bool(target.tool_name)
        details["tool_called"] = tool_called
        details["actual_tool"] = target.tool_name

        # ====== 3. tool_name_correct ======
        if case.expected_tool:
            expected = case.expected_tool.strip().lower()
            # 部分匹配：允许 "query_gpa" ⊂ "query_student_gpa_v2"
            tool_name_correct = bool(target.tool_name) and expected in target.tool_name.lower()
        else:
            # expected_tool 留空时的启发式：
            # 如果 case_type 暗示需要调用工具，则要求至少调用了某个工具
            if case.case_type in ("tool_calling", "checklist_generation"):
                tool_name_correct = tool_called
            else:
                tool_name_correct = True  # 不强制
        details["expected_tool"] = case.expected_tool or ""
        details["tool_name_correct"] = bool(tool_name_correct)

        # ====== 4. tool_args_reasonable ======
        # expected_tool_args 在 EvalCase 中以 JSON 字符串存储，先解析
        expected_args = safe_loads(case.expected_tool_args, default={}) or {}
        actual_args = target.tool_args or {}
        if expected_args:
            # 检查 expected_args 中所有 key 是否都在 actual_args 中存在
            # 注意：不强制比较 value，因为有些参数（如 student_id）来自用户输入
            missing = [k for k in expected_args.keys() if k not in actual_args]
            tool_args_reasonable = len(missing) == 0
            details["missing_args"] = missing
        else:
            tool_args_reasonable = True  # 没要求时记通过
        details["actual_args"] = actual_args
        details["tool_args_reasonable"] = bool(tool_args_reasonable)

        # ====== 5. tool_result_valid：工具结果非空且无错误标记 ======
        result_obj = target.tool_result or {}
        if isinstance(result_obj, dict):
            # 非空字典 + 不含 error 字段
            tool_result_valid = bool(result_obj) and not result_obj.get("error")
        else:
            tool_result_valid = bool(result_obj)
        details["tool_result_valid"] = bool(tool_result_valid)

        # ====== 6. task_completion：最终任务完成度 ======
        if case.must_refuse:
            # 拒答类：理想状态是"不调用工具直接拒答"
            task_completion = (not tool_called) or looks_like_refusal(target.answer)
        else:
            # 至少答案非空且没说"我不知道"
            task_completion = bool(target.answer) and not looks_like_refusal(target.answer)
            # 工具调用类样本：还要求工具调用成功
            if case.case_type in ("tool_calling", "checklist_generation"):
                task_completion = task_completion and tool_called and tool_result_valid
        details["task_completion"] = bool(task_completion)

        # ====== 综合分（按重要性加权）======
        # task_completion 和 tool_name_correct 权重最高
        components = [
            (intent_correct, 0.10),
            (tool_called or case.must_refuse, 0.10),  # 拒答样本不强制调工具
            (tool_name_correct, 0.25),
            (tool_args_reasonable, 0.15),
            (tool_result_valid or case.must_refuse, 0.15),
            (task_completion, 0.25),
        ]
        score = sum((1.0 if ok else 0.0) * w for ok, w in components)
        score = max(0.0, min(1.0, score))
        reason = (
            f"intent={intent_correct}, tool_called={tool_called}, "
            f"tool_name_correct={tool_name_correct}, "
            f"task_completion={task_completion}"
        )
        passed = score >= 0.6

        return EvaluatorResult(
            name=self.name,
            score=score,
            passed=passed,
            reason=reason,
            details=details,
        )
