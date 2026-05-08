"""工程指标评估：延迟、成功率、超时。

【为什么需要工程指标】
质量好但响应 30 秒的系统在生产中是不可用的。
评测要把"工程可用性"也纳入考量。

【SLA 设计】
默认：
- ≤ 8 秒：满分（用户感知良好）
- 8 ~ 20 秒：线性掉分
- ≥ 20 秒：0 分（超时）

可在生产中根据业务调整。
"""
from __future__ import annotations

from app.evaluators.base import BaseEvaluator, EvaluatorResult, TargetOutput
from app.models import EvalCase


# SLA 阈值常量
GOOD_LATENCY_MS = 8000.0   # 8 秒以内：满分
MAX_LATENCY_MS = 20000.0   # 20 秒以上：0 分


class CostLatencyEvaluator(BaseEvaluator):
    name = "latency"

    def evaluate(self, case: EvalCase, target: TargetOutput) -> EvaluatorResult:
        details = {
            "latency_ms": round(target.latency_ms, 2),
            "success": target.success,
            "error_message": target.error_message,
        }

        # ====== 调用失败：直接 0 分 ======
        if not target.success:
            return EvaluatorResult(
                name=self.name,
                score=0.0,
                passed=False,
                reason=f"调用失败：{target.error_message}",
                details={
                    **details,
                    # 是否是超时类失败（用于错误归因）
                    "timeout_flag": "timeout" in (target.error_message or "").lower(),
                },
            )

        # ====== 计算延迟分数 ======
        latency = target.latency_ms
        timeout_flag = latency > MAX_LATENCY_MS
        details["timeout_flag"] = timeout_flag

        if latency <= GOOD_LATENCY_MS:
            # 8 秒内：满分
            score = 1.0
        elif latency >= MAX_LATENCY_MS:
            # 20 秒以上：0 分
            score = 0.0
        else:
            # 8~20 秒之间：线性插值
            # 例如 14 秒：(14000 - 8000) / (20000 - 8000) = 0.5；score = 1 - 0.5 = 0.5
            score = 1.0 - (latency - GOOD_LATENCY_MS) / (MAX_LATENCY_MS - GOOD_LATENCY_MS)
            score = max(0.0, min(1.0, score))
        details["latency_score"] = round(score, 4)

        passed = latency <= MAX_LATENCY_MS
        reason = f"latency={latency:.0f}ms, score={score:.2f}"

        return EvaluatorResult(
            name=self.name,
            score=score,
            passed=passed,
            reason=reason,
            details=details,
        )
