"""检索评分器：评估 RAG 检索是否命中关键来源 / 上下文。

【RAG 检索质量评估的三个角度】
1. source_hit：检索结果是否包含期望的源文件名（最直接的硬指标）
2. context_similarity：检索文本与人工标注 golden_context 的语义相似度
3. keyword_recall：关键词在检索文本中的召回率（兜底指标）

【兼容性设计】
- 同时支持 contexts 字段和 citations 字段（两者结构类似，命名不同）
- 字段名兼容多种风格：source/filename/file/doc_name 都被识别为"来源"
"""
from __future__ import annotations

from typing import List

from app.evaluators.base import (
    BaseEvaluator,
    EvaluatorResult,
    TargetOutput,
    keyword_coverage,
    split_keywords,
)
from app.models import EvalCase
from app.services.embedding_service import compute_similarity


def _flatten_text(items: List) -> List[str]:
    """从 contexts/citations 中提取纯文本。

    项目1的 chunk 可能有不同字段命名，这里做兼容：
    优先级：content > text > chunk > passage > snippet
    """
    texts = []
    for it in items:
        if isinstance(it, str):
            texts.append(it)
        elif isinstance(it, dict):
            for key in ("content", "text", "chunk", "passage", "snippet"):
                if key in it and it[key]:
                    texts.append(str(it[key]))
                    break
            else:
                # for...else：上面 break 没触发时执行 → 兜底序列化
                texts.append(str(it))
    return texts


def _flatten_sources(items: List) -> List[str]:
    """提取来源文件名（兼容多种字段命名）。"""
    sources = []
    for it in items:
        if isinstance(it, dict):
            for key in ("source", "filename", "file", "doc_name", "doc"):
                if key in it and it[key]:
                    sources.append(str(it[key]))
                    break
    return sources


class RetrievalEvaluator(BaseEvaluator):
    name = "retrieval"

    def evaluate(self, case: EvalCase, target: TargetOutput) -> EvaluatorResult:
        details = {}

        # ====== 准备阶段：提取检索文本和来源 ======
        # 优先使用 contexts；若为空则退化使用 citations 中的 content（兜底）
        ctx_texts = _flatten_text(target.contexts)
        if not ctx_texts:
            ctx_texts = _flatten_text(target.citations)
        # 来源去重不需要（数量本身有意义）
        ctx_sources = _flatten_sources(target.contexts) + _flatten_sources(target.citations)

        details["context_count"] = len(ctx_texts)
        details["citation_sources"] = ctx_sources

        # ====== 1. source_hit：是否引用了 expected_source ======
        if case.expected_source:
            es = case.expected_source.strip().lower()
            # in 而不是 == 是为了支持部分匹配，例如
            # expected_source="scholarship_v1.md" 应能命中 "policies/scholarship_v1.md"
            source_hit = any(es in s.lower() for s in ctx_sources) if ctx_sources else False
        else:
            # 没要求时记通过（不扣分）
            source_hit = True
        details["source_hit"] = bool(source_hit)
        details["expected_source"] = case.expected_source or ""

        # ====== 2. context_similarity：语义相似度 ======
        # 用 sentence-transformers 计算 golden_context 与每个检索文本的余弦相似度，
        # 取最大值作为"最佳命中"的相似度
        if case.golden_context and ctx_texts:
            sims = [compute_similarity(case.golden_context, t) for t in ctx_texts]
            best_sim = max(sims) if sims else 0.0
        else:
            best_sim = 0.0
        details["context_similarity"] = round(best_sim, 4)

        # ====== 3. 关键词召回（fallback）======
        # 当没有 golden_context 时，用关键词在检索文本中的命中率作为兜底
        keywords = split_keywords(case.expected_keywords)
        if keywords and ctx_texts:
            joined = "\n".join(ctx_texts)
            kw_recall = keyword_coverage(joined, keywords)
        else:
            kw_recall = 0.0
        details["keyword_recall"] = round(kw_recall, 4)

        # ====== 4. context_hit：综合判定是否命中 ======
        # 按可用信号的优先级判断
        if case.golden_context:
            context_hit = best_sim >= 0.6
        elif case.expected_source:
            context_hit = source_hit
        elif keywords:
            context_hit = kw_recall >= 0.5
        else:
            # 啥标注都没有时：检索到东西就算命中
            context_hit = bool(ctx_texts)
        details["context_hit"] = bool(context_hit)

        # ====== 5. recall_like_score：综合分 ======
        # 把可用的信号求平均，避免缺信号导致分数失真
        score_components = []
        if case.expected_source:
            score_components.append(1.0 if source_hit else 0.0)
        if case.golden_context:
            score_components.append(best_sim)
        if keywords:
            score_components.append(kw_recall)

        if not score_components:
            # 没有任何标注信息，只能依赖 contexts 是否非空
            score = 1.0 if ctx_texts else 0.0
        else:
            score = sum(score_components) / len(score_components)
        # 截断到 [0, 1] 区间，防止意外的浮点数越界
        score = max(0.0, min(1.0, score))
        details["recall_like_score"] = round(score, 4)

        passed = score >= 0.6
        reason = (
            f"source_hit={source_hit}, similarity={best_sim:.2f}, kw_recall={kw_recall:.2f}"
            if ctx_texts
            else "未返回任何上下文 / 引用"
        )

        return EvaluatorResult(
            name=self.name,
            score=score,
            passed=passed,
            reason=reason,
            details=details,
        )
