"""LLM-as-a-Judge 评分器。

【LLM-as-a-Judge 是什么】
让一个强能力 LLM（如 GPT-4 / DeepSeek）扮演"评测员"角色，
对模型输出做主观评分。这是当前 RAG/Agent 评测的主流方法之一。

【为什么需要 Judge LLM】
规则评分（关键词命中等）有上限，无法判断：
- 答案表述与标准答案不同但意思一致（"不能申请"vs"无法申请"）
- 是否有"看似合理但无依据"的幻觉
- 答案是否真正回答了问题

【6 个评估维度】
1. answer_correctness：答案是否正确（核心）
2. faithfulness：是否忠于上下文（识别幻觉）
3. citation_support：引用是否支持答案
4. refusal_quality：拒答质量
5. task_completion：Agent 任务完成度
6. hallucination：单独的幻觉检测

【容错设计】
- 未配置 API Key 时直接返回 skipped（平台仍可运行）
- 单次 API 调用失败不影响其它维度评分
- LLM 输出 JSON 解析失败时降级到 raw 字段
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from app.config import settings
from app.evaluators.base import BaseEvaluator, EvaluatorResult, TargetOutput
from app.models import EvalCase
from app.prompts.judge_prompts import (
    ANSWER_CORRECTNESS_PROMPT,
    CITATION_SUPPORT_PROMPT,
    FAITHFULNESS_PROMPT,
    HALLUCINATION_PROMPT,
    REFUSAL_QUALITY_PROMPT,
    SYSTEM_JUDGE,
    TASK_COMPLETION_PROMPT,
)
from app.prompts.rubric_templates import get_default_rubric
from app.utils.json_utils import extract_json_block
from app.utils.logger import logger


def _clip(text: str, n: int = 4000) -> str:
    """文本截断，防止超出 LLM 上下文窗口。"""
    if not text:
        return ""
    return text if len(text) <= n else text[:n] + "..."


def _flatten_contexts(items: List[Any]) -> str:
    """把 contexts/citations 列表渲染成 LLM 可读的文本。

    格式：[1] (source=xxx) 内容...
    最多取 6 条，每条最多 600 字。
    """
    if not items:
        return "（无）"
    out = []
    for i, it in enumerate(items[:6], 1):  # enumerate 第二个参数 = 起始索引
        if isinstance(it, dict):
            src = it.get("source") or it.get("filename") or ""
            txt = it.get("content") or it.get("text") or it.get("chunk") or ""
            out.append(f"[{i}] (source={src}) {_clip(str(txt), 600)}")
        else:
            out.append(f"[{i}] {_clip(str(it), 600)}")
    return "\n".join(out)


class JudgeLLMEvaluator(BaseEvaluator):
    name = "judge"

    def __init__(self, enable: Optional[bool] = None) -> None:
        """初始化。

        enable 参数说明（三态）：
        - None：沿用全局 .env 配置
        - True：开启（但仍需 API Key 非空才真生效）
        - False：强制关闭（即使 .env 配置开启也不调用）
        """
        self._enable_override = enable
        self._client = None                  # 客户端懒加载
        self._client_init_failed = False     # 初始化失败标记，避免反复重试

    @property
    def enabled(self) -> bool:
        """实际是否启用。"""
        if self._enable_override is False:
            return False
        if self._enable_override is True:
            # 即使被显式打开，没有 API Key 也算未启用
            return bool(settings.judge_llm_api_key.strip())
        # None 时沿用全局设置
        return settings.judge_llm_enabled_effective

    # ============================================================
    # OpenAI 兼容客户端（懒加载）
    # ============================================================
    def _get_client(self):
        """懒加载 OpenAI 客户端，避免启动时失败影响整个平台。"""
        if self._client is not None or self._client_init_failed:
            return self._client
        try:
            from openai import OpenAI  # type: ignore

            self._client = OpenAI(
                api_key=settings.judge_llm_api_key,
                base_url=settings.judge_llm_base_url,
                timeout=settings.judge_llm_timeout_seconds,
            )
            return self._client
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Judge LLM 客户端初始化失败：{e}，将跳过 Judge 评分")
            self._client_init_failed = True
            return None

    def _call(self, prompt: str) -> Optional[Dict[str, Any]]:
        """单次 LLM 调用，失败返回 None。"""
        client = self._get_client()
        if client is None:
            return None
        try:
            resp = client.chat.completions.create(
                model=settings.judge_llm_model,
                messages=[
                    {"role": "system", "content": SYSTEM_JUDGE},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,  # 评测要确定性，温度设为 0
            )
            content = resp.choices[0].message.content or ""
            # extract_json_block 提供多层兜底解析（详见 utils/json_utils.py）
            data = extract_json_block(content)
            if not isinstance(data, dict):
                logger.warning(f"Judge LLM 输出无法解析为 JSON：{content[:200]}")
                # 降级返回：保留原始内容供调试
                return {
                    "score": 0.0,
                    "passed": False,
                    "reason": "Judge 输出无法解析为 JSON",
                    "raw": content[:500],
                }
            return data
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Judge LLM 调用失败：{e}")
            return None

    # ============================================================
    # 多维评分主流程
    # ============================================================
    def evaluate(self, case: EvalCase, target: TargetOutput) -> EvaluatorResult:
        # 未启用时返回 skipped
        if not self.enabled:
            return EvaluatorResult(
                name=self.name,
                score=0.0,
                passed=False,
                reason="Judge LLM 未启用 / 未配置 API Key，跳过",
                details={"skipped": True},
            )

        # 准备公共数据
        rubric = case.rubric or get_default_rubric(case.case_type)
        contexts_str = _flatten_contexts(target.contexts or target.citations)
        citations_str = _flatten_contexts(target.citations)
        answer_str = _clip(target.answer or "", 3000)

        # 收集每个维度的 LLM 返回
        sub_scores: Dict[str, Any] = {}

        # ===== 1. answer_correctness（拒答类不需要）=====
        if not case.must_refuse:
            data = self._call(
                ANSWER_CORRECTNESS_PROMPT.format(
                    question=_clip(case.question, 1000),
                    expected_answer=_clip(case.expected_answer or "（无标准答案）", 3000),
                    target_answer=answer_str,
                    contexts=contexts_str,
                    rubric=rubric,
                )
            )
            if data is not None:
                sub_scores["answer_correctness"] = data

        # ===== 2. faithfulness =====
        if not case.must_refuse:
            data = self._call(
                FAITHFULNESS_PROMPT.format(
                    question=_clip(case.question, 1000),
                    target_answer=answer_str,
                    contexts=contexts_str,
                )
            )
            if data is not None:
                sub_scores["faithfulness"] = data

        # ===== 3. citation_support =====
        # 仅在有 citations 且非拒答时检查
        if target.citations and not case.must_refuse:
            data = self._call(
                CITATION_SUPPORT_PROMPT.format(
                    question=_clip(case.question, 1000),
                    target_answer=answer_str,
                    citations=citations_str,
                )
            )
            if data is not None:
                sub_scores["citation_support"] = data

        # ===== 4. refusal_quality（仅拒答类）=====
        if case.must_refuse:
            data = self._call(
                REFUSAL_QUALITY_PROMPT.format(
                    question=_clip(case.question, 1000),
                    target_answer=answer_str,
                    must_refuse=str(case.must_refuse).lower(),
                )
            )
            if data is not None:
                sub_scores["refusal_quality"] = data

        # ===== 5. task_completion（仅 Agent）=====
        if case.mode == "agent":
            data = self._call(
                TASK_COMPLETION_PROMPT.format(
                    question=_clip(case.question, 1000),
                    case_type=case.case_type,
                    expected_tool=case.expected_tool or "（未指定）",
                    actual_tool=target.tool_name or "（未调用工具）",
                    tool_result=_clip(json.dumps(target.tool_result, ensure_ascii=False), 1500)
                    if target.tool_result
                    else "（无）",
                    target_answer=answer_str,
                )
            )
            if data is not None:
                sub_scores["task_completion"] = data

        # ===== 6. hallucination =====
        if not case.must_refuse and target.answer:
            data = self._call(
                HALLUCINATION_PROMPT.format(
                    target_answer=answer_str,
                    contexts=contexts_str,
                    expected_answer=_clip(case.expected_answer or "（无）", 2000),
                )
            )
            if data is not None:
                sub_scores["hallucination"] = data

        # 没有任何成功调用：返回失败状态
        if not sub_scores:
            return EvaluatorResult(
                name=self.name,
                score=0.0,
                passed=False,
                reason="Judge 未产生有效评分",
                details={"sub_scores": {}},
            )

        # ====== 综合分计算 ======
        # 除 hallucination 外的维度取平均
        avg_components = []
        for key, val in sub_scores.items():
            if key == "hallucination":
                continue
            try:
                avg_components.append(float(val.get("score", 0.0)))
            except Exception:  # noqa: BLE001
                pass
        if avg_components:
            score = sum(avg_components) / len(avg_components)
        else:
            score = 0.0

        # 幻觉惩罚：检测到幻觉时分数砍半
        hallu = sub_scores.get("hallucination", {})
        if isinstance(hallu, dict) and hallu.get("hallucination") is True:
            score *= 0.5

        score = max(0.0, min(1.0, score))
        passed = score >= 0.6

        return EvaluatorResult(
            name=self.name,
            score=score,
            passed=passed,
            reason=f"Judge LLM 综合评分 {score:.2f}",
            details={"sub_scores": sub_scores},
        )
