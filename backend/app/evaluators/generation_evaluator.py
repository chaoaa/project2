"""答案生成质量评估。

【评估角度】
1. answer_relevance：答案与问题的相关性（避免答非所问）
2. answer_similarity：与标准答案的语义相似度（多个表述可同分）
3. keyword_coverage：关键词覆盖率（硬性指标）
4. hallucination_risk：幻觉风险（规则版，不依赖 LLM）

【为什么需要"规则版幻觉检测"】
LLM-as-a-Judge 是可选的。即使没启用 Judge，也能给出基本幻觉风险评估。
当 contexts 为空但答案非空且非拒答时，幻觉风险显著提高。
"""
from __future__ import annotations

from app.evaluators.base import (
    BaseEvaluator,
    EvaluatorResult,
    TargetOutput,
    keyword_coverage,
    looks_like_refusal,
    split_keywords,
)
from app.models import EvalCase
from app.services.embedding_service import compute_similarity


# 答案中出现明确"引用书名号"的模式：可作为引用强度参考（暂未启用）
HALLUCINATION_RISK_PATTERNS = [
    "根据《",
    "依据《",
]


class GenerationEvaluator(BaseEvaluator):
    name = "generation"

    def evaluate(self, case: EvalCase, target: TargetOutput) -> EvaluatorResult:
        details = {}
        # strip() 确保不会因为前后空格判错"非空"
        answer = (target.answer or "").strip()

        # ====== 1. answer_relevance ======
        # 用问题与答案的语义相似度衡量"是否答非所问"
        # 注意这是粗略的代理指标，不能当作正确性
        relevance = compute_similarity(case.question, answer) if answer else 0.0
        details["answer_relevance"] = round(relevance, 4)

        # ====== 2. answer_similarity ======
        # 与 expected_answer 比较：表述可不同，但语义应相近
        if case.expected_answer:
            similarity = compute_similarity(case.expected_answer, answer)
        else:
            similarity = 0.0
        details["answer_similarity"] = round(similarity, 4)
        details["has_expected_answer"] = bool(case.expected_answer)

        # ====== 3. keyword_coverage ======
        keywords = split_keywords(case.expected_keywords)
        kw_cov = keyword_coverage(answer, keywords) if keywords else 0.0
        details["keyword_coverage"] = round(kw_cov, 4)

        # ====== 4. hallucination_risk（规则版）======
        # 几个启发式规则：
        ctx_count = len(target.contexts) + len(target.citations)
        if case.must_refuse:
            # 拒答样本：评估目标是"是否拒答"，幻觉指标不适用
            hallu_risk = 0.0
        elif not answer:
            # 答案为空：没东西可幻觉
            hallu_risk = 0.0
        elif ctx_count == 0 and not looks_like_refusal(answer):
            # 检索为空但答案非空且非拒答 → 高度可疑
            hallu_risk = 0.7
        elif similarity > 0 and similarity < 0.3 and case.expected_answer:
            # 与标准答案相似度极低 → 中等可疑（有可能跑偏了）
            hallu_risk = 0.5
        else:
            hallu_risk = 0.1
        details["hallucination_risk"] = round(hallu_risk, 4)

        # ====== 5. 综合分 ======
        if case.must_refuse:
            # 拒答样本：硬指标（拒答 = 满分；不拒 = 0.2）
            refused = bool(target.refused) or looks_like_refusal(answer)
            score = 1.0 if refused else 0.2
            reason = "正确拒答" if refused else "应当拒答但未拒答"
        else:
            # 普通样本：按可用信号加权平均
            # components = [(指标名, 值, 权重)]
            components = []
            if case.expected_answer:
                components.append(("similarity", similarity, 0.5))
            if keywords:
                components.append(("keywords", kw_cov, 0.3))
            components.append(("relevance", relevance, 0.2))

            total_w = sum(w for _, _, w in components)
            if total_w == 0:
                score = relevance
            else:
                score = sum(v * w for _, v, w in components) / total_w

            # 幻觉惩罚：风险 0.5 时分数打 0.75 折，风险 1.0 时打 0.5 折
            score *= 1.0 - 0.5 * hallu_risk
            score = max(0.0, min(1.0, score))
            reason = (
                f"similarity={similarity:.2f}, kw_coverage={kw_cov:.2f}, "
                f"hallu_risk={hallu_risk:.2f}"
            )

        passed = score >= 0.6
        return EvaluatorResult(
            name=self.name,
            score=score,
            passed=passed,
            reason=reason,
            details=details,
        )
