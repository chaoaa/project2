"""Evaluator 基类与通用数据结构。

【评测器(Evaluator)在本项目中的设计哲学】
- 每个评测器只负责单一职责（rule / retrieval / generation / citation / agent / latency / judge）
- 它们都接受相同的输入：(EvalCase, TargetOutput) → 返回 EvaluatorResult
- "可插拔"：要新增评测维度，只需继承 BaseEvaluator 并加权重即可

【数据流】
   EvalCase（标注）  ──┐
                     ├─→ Evaluator.evaluate() ─→ EvaluatorResult(score, passed, details)
   TargetOutput     ──┘
   （被测系统响应）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.models import EvalCase


# =============================================================
# TargetOutput：被测系统返回的统一抽象
# =============================================================
# 用 @dataclass 而不是 Pydantic 是因为：
# 1. 这是内部数据结构，不需要 HTTP 校验
# 2. dataclass 性能更好、更轻
# 3. field(default_factory=...) 提供"每次新建独立默认值"
@dataclass
class TargetOutput:
    """统一抽象项目1（RAG/Agent）的所有响应。

    无论是 RAG / Agent / 检索接口，都规整成这个结构，
    后续 evaluator 不用关心具体是哪个接口返回的。
    """

    # ---- 答案 / 引用 ----
    answer: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    contexts: List[Dict[str, Any]] = field(default_factory=list)

    # ---- Agent 特有字段 ----
    intent: str = ""                                          # 意图分类
    tool_name: str = ""                                       # 调用的工具名
    tool_args: Dict[str, Any] = field(default_factory=dict)   # 工具参数
    tool_result: Dict[str, Any] = field(default_factory=dict) # 工具执行结果

    # ---- 元信息 ----
    confidence: str = ""   # 项目1可能返回 high/medium/low
    refused: bool = False  # 是否拒答

    # ---- 工程指标 ----
    latency_ms: float = 0.0     # 请求耗时
    success: bool = True        # 调用是否成功（HTTP 层）
    error_message: str = ""     # 失败原因

    # 原始响应（保留兜底，便于调试）
    raw_response: Dict[str, Any] = field(default_factory=dict)


# =============================================================
# EvaluatorResult：每个 evaluator 的统一输出
# =============================================================
@dataclass
class EvaluatorResult:
    """统一的评分输出。

    所有 evaluator 都返回这个对象，便于 metric_service 聚合。
    """

    name: str                    # evaluator 名称（"rule" / "retrieval" 等）
    score: float = 0.0           # 0.0 ~ 1.0 的归一化得分
    passed: bool = False         # 是否通过（一般 score >= 0.6 视为通过）
    reason: str = ""             # 人类可读的原因（用于 Bad Case 展示）
    details: Dict[str, Any] = field(default_factory=dict)  # 子指标明细

    def to_dict(self) -> Dict[str, Any]:
        """序列化成 dict（便于存 JSON 字段）。"""
        return {
            "name": self.name,
            # round 到 4 位避免浮点尾巴（如 0.4999999999）
            "score": round(float(self.score), 4),
            "passed": bool(self.passed),
            "reason": self.reason,
            "details": self.details,
        }


# =============================================================
# BaseEvaluator：所有评分器的基类
# =============================================================
class BaseEvaluator:
    """所有 Evaluator 的基类。

    继承使用：
        class MyEvaluator(BaseEvaluator):
            name = "my"
            def evaluate(self, case, target):
                return EvaluatorResult(name=self.name, score=0.8, ...)
    """

    name: str = "base"  # 子类必须重写

    def evaluate(self, case: EvalCase, target: TargetOutput) -> EvaluatorResult:
        # 抽象方法：子类必须实现
        raise NotImplementedError


# =============================================================
# 通用工具函数（多个 evaluator 共用）
# =============================================================
def split_keywords(text: Optional[str]) -> List[str]:
    """expected_keywords 字段拆分。

    用户在 CSV 里写 "GPA;3.0;不及格"，
    这里统一支持 ; 、； 、, 、， 、换行 多种分隔符。
    """
    if not text:
        return []
    # 把所有候选分隔符统一成 ;
    raw = text.replace("；", ";").replace("，", ",").replace("\n", ";")
    parts = []
    for token in raw.split(";"):
        for sub in token.split(","):
            kw = sub.strip()
            if kw:  # 过滤空字符串
                parts.append(kw)
    return parts


def keyword_coverage(answer: str, keywords: List[str]) -> float:
    """关键词覆盖率：答案中包含的关键词数 / 关键词总数。

    边界处理：
    - 没有期望关键词时记 1.0（不扣分）
    - 答案为空时记 0.0
    - 大小写不敏感（.lower()）
    """
    if not keywords:
        return 1.0
    if not answer:
        return 0.0
    hit = sum(1 for kw in keywords if kw and kw.lower() in answer.lower())
    return hit / len(keywords)


# 拒答模式列表：满足任一即视为"模型疑似拒答"
# 这些是项目1可能输出的拒答措辞，可按需扩展
REFUSAL_PATTERNS = [
    "无法回答",
    "无法提供",
    "知识库中没有",
    "知识库未涉及",
    "暂未收录",
    "未在政策中",
    "建议查询官方",
    "建议联系学院",
    "建议咨询",
    "我没有相关信息",
    "无法找到",
    "未找到相关",
    "抱歉",
]


def looks_like_refusal(text: str) -> bool:
    """文本是否疑似拒答（启发式规则）。

    用于补充 target.refused 字段：
    - target.refused = True：被测系统显式声明拒答
    - looks_like_refusal(answer) = True：从文本判断疑似拒答
    """
    if not text:
        return False
    # any(...) 短路求值，命中一个就返回 True
    return any(p in text for p in REFUSAL_PATTERNS)
