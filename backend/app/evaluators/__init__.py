"""Evaluator 包：定义各种评分器。

【这个 __init__.py 的作用】
1. 让 `from app.evaluators import RuleEvaluator` 这样的简短 import 可用
2. 集中管理对外暴露的类，便于其他模块统一导入

【如何新增 evaluator】
1. 在本目录新建 my_evaluator.py，继承 BaseEvaluator
2. 在这里 import 并加到 __all__
3. 在 services/eval_runner.py 中实例化并加入评测流程
4. 在 config.py 的 EVAL_WEIGHTS 中加权重
"""
from app.evaluators.base import BaseEvaluator, EvaluatorResult, TargetOutput
from app.evaluators.rule_evaluator import RuleEvaluator
from app.evaluators.retrieval_evaluator import RetrievalEvaluator
from app.evaluators.generation_evaluator import GenerationEvaluator
from app.evaluators.citation_evaluator import CitationEvaluator
from app.evaluators.agent_evaluator import AgentEvaluator
from app.evaluators.cost_latency_evaluator import CostLatencyEvaluator
from app.evaluators.judge_llm import JudgeLLMEvaluator

# __all__ 控制 from app.evaluators import * 时导出的内容
# 也是给 IDE / 文档工具的"对外 API 清单"
__all__ = [
    "BaseEvaluator",
    "EvaluatorResult",
    "TargetOutput",
    "RuleEvaluator",
    "RetrievalEvaluator",
    "GenerationEvaluator",
    "CitationEvaluator",
    "AgentEvaluator",
    "CostLatencyEvaluator",
    "JudgeLLMEvaluator",
]
