"""引用准确性评估。

【为什么单独评估引用】
RAG 系统的核心价值是"可追溯"——回答必须有出处。
没有引用 / 引用错源 / 引用与答案无关 都属于严重质量问题。

【评估维度】
1. has_citation：是否有引用
2. citation_source_correct：引用源是否匹配 expected_source
3. citation_supports_answer：引用片段是否在语义上支持答案
4. citation_count_reasonable：引用数量是否合理（太多太少都不好）
"""
from __future__ import annotations

from typing import List

from app.evaluators.base import BaseEvaluator, EvaluatorResult, TargetOutput
from app.models import EvalCase
from app.services.embedding_service import compute_similarity


def _flatten_citations(items) -> List[dict]:
    """筛选掉非 dict 类型，只保留可解析的引用。"""
    out = []
    for it in items:
        if isinstance(it, dict):
            out.append(it)
    return out


def _get_citation_source(c: dict) -> str:
    """从引用 dict 中提取 source 字段（兼容多种命名）。"""
    for key in ("source", "filename", "file", "doc_name", "doc"):
        if key in c and c[key]:
            return str(c[key])
    return ""


def _get_citation_text(c: dict) -> str:
    """从引用 dict 中提取正文内容（兼容多种命名）。"""
    for key in ("content", "text", "chunk", "passage", "snippet"):
        if key in c and c[key]:
            return str(c[key])
    return ""


class CitationEvaluator(BaseEvaluator):
    name = "citation"

    def evaluate(self, case: EvalCase, target: TargetOutput) -> EvaluatorResult:
        details = {}
        cits = _flatten_citations(target.citations)
        details["citation_count"] = len(cits)

        # ====== 1. has_citation ======
        has_citation = len(cits) > 0
        details["has_citation"] = has_citation

        # ====== 拒答样本：放宽要求（没引用也是合理的）======
        if case.must_refuse:
            score = 1.0 if not target.answer or target.refused or len(cits) == 0 else 0.8
            return EvaluatorResult(
                name=self.name,
                score=score,
                passed=True,
                reason="拒答样本，引用宽松通过",
                details=details,
            )

        # ====== 2. citation_source_correct：引用源匹配 ======
        if case.expected_source:
            es = case.expected_source.strip().lower()
            sources = [_get_citation_source(c).lower() for c in cits]
            # 部分匹配：支持路径前缀差异
            source_correct = any(es in s for s in sources if s)
        else:
            source_correct = True  # 没要求时记通过
        details["citation_source_correct"] = bool(source_correct)
        details["expected_source"] = case.expected_source or ""
        details["actual_sources"] = [_get_citation_source(c) for c in cits]

        # ====== 3. citation_supports_answer：引用与答案的语义相似度 ======
        # 取所有引用中与答案相似度的最大值
        # 这个指标可识别"引用了正确的源，但内容与答案无关"的情况
        answer = target.answer or ""
        if cits and answer:
            sims = [compute_similarity(answer, _get_citation_text(c)) for c in cits]
            sims = [s for s in sims if s > 0]
            best_sup = max(sims) if sims else 0.0
        else:
            best_sup = 0.0
        details["citation_supports_answer"] = round(best_sup, 4)

        # ====== 4. citation_count_reasonable：数量合理性 ======
        # 1~5 条是常见的合理范围；
        # 0 条 = 没引用；6~8 条 = 偏多但可接受；>8 条 = 过度引用，可能是检索阈值过低
        cnt = len(cits)
        if cnt == 0:
            count_score = 0.0
        elif 1 <= cnt <= 5:
            count_score = 1.0
        elif cnt <= 8:
            count_score = 0.7
        else:
            count_score = 0.4
        details["citation_count_reasonable"] = round(count_score, 4)

        # ====== 5. 综合分 ======
        if not has_citation:
            # 没引用：如果要求了 expected_source 严重扣分；否则只是"没要求所以无所谓"
            score = 0.1 if case.expected_source else 0.4
            reason = "缺少引用" if case.expected_source else "无引用，但样本未要求"
        else:
            # 加权：source 0.4 + 相似度 0.4 + 数量 0.2
            score = (
                (1.0 if source_correct else 0.2) * 0.4
                + best_sup * 0.4
                + count_score * 0.2
            )
            reason = (
                f"source_correct={source_correct}, support={best_sup:.2f}, count={cnt}"
            )
        score = max(0.0, min(1.0, score))
        passed = score >= 0.6

        return EvaluatorResult(
            name=self.name,
            score=score,
            passed=passed,
            reason=reason,
            details=details,
        )
