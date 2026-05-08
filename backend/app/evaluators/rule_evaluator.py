"""规则评分器：基于硬性规则的检查。

【角色定位】
- 三层评分（规则 / 语义 / Judge LLM）的最底层、最便宜、最确定性
- 哪怕没有 sentence-transformers 和 Judge LLM，规则评分也能给出基本评估

【检查项】
1. 答案非空
2. 关键词命中率
3. 拒答正确性（must_refuse 配对）
4. 格式合法性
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


class RuleEvaluator(BaseEvaluator):
    name = "rule"

    def evaluate(self, case: EvalCase, target: TargetOutput) -> EvaluatorResult:
        details = {}

        # ====== 1. 答案是否非空 ======
        non_empty = bool(target.answer and target.answer.strip())
        details["non_empty_answer"] = non_empty

        # ====== 2. 关键词命中率 ======
        # split_keywords 自动处理 ; 、, 、； 、， 、换行 等分隔符
        keywords = split_keywords(case.expected_keywords)
        kw_score = keyword_coverage(target.answer, keywords)
        details["keyword_match_score"] = round(kw_score, 4)
        details["expected_keywords"] = keywords

        # ====== 3. 拒答正确性 ======
        # 拒答信号有两个来源：
        #   a) 被测系统显式 refused 字段（项目1可能直接返回）
        #   b) 答案文本疑似拒答措辞（启发式规则）
        actually_refused = bool(target.refused) or looks_like_refusal(target.answer)
        if case.must_refuse:
            # 应当拒答的样本：实际拒答了 = 正确
            refusal_correct = actually_refused
        else:
            # 不应拒答的样本：实际未拒答 = 正确
            refusal_correct = not actually_refused
        details["must_refuse"] = bool(case.must_refuse)
        details["actually_refused"] = bool(actually_refused)
        details["refusal_correct"] = bool(refusal_correct)

        # ====== 4. 格式合法性 ======
        # retrieve 模式只检索不答题，contexts 不为空就算合法
        if case.mode == "retrieve":
            format_valid = len(target.contexts) > 0
        elif case.must_refuse:
            # 拒答样本：不要求关键词，但答案不能完全为空（要给出拒答措辞）
            format_valid = non_empty
        else:
            format_valid = non_empty
        details["format_valid"] = bool(format_valid)

        # ====== 5. 综合分（按样本类型采用不同公式）======
        if case.must_refuse:
            # 拒答类样本：refusal_correct 是硬指标，0/1 二选一
            score = 1.0 if refusal_correct else 0.0
            reason = "拒答正确" if refusal_correct else "应当拒答但未拒答"
        else:
            # 普通样本：加权求和
            #   non_empty * 0.3 + kw_score * 0.5 + format_valid * 0.2
            score = (
                (1.0 if non_empty else 0.0) * 0.3
                + kw_score * 0.5
                + (1.0 if format_valid else 0.0) * 0.2
            )
            # "不该拒答却拒答了"也要扣分：乘 0.3 惩罚
            if actually_refused and not case.must_refuse:
                score *= 0.3
                reason = "不应拒答但模型拒答了"
            else:
                reason = (
                    f"关键词命中率 {kw_score:.2f}"
                    + ("，答案为空" if not non_empty else "")
                )

        # passed 需要同时满足：分数 >= 0.6 和 拒答配对正确
        passed = score >= 0.6 and refusal_correct
        return EvaluatorResult(
            name=self.name,
            score=score,
            passed=passed,
            reason=reason,
            details=details,
        )
