"""综合指标计算：汇总各 evaluator 的结果，计算 overall_score。

【两个层级】
1. 单条 case 层级：compute_overall_score()
   - 把多个 evaluator 的分数按权重合并成 overall_score
   - 决定该 case 是否 passed
2. 整个 run 层级：aggregate_run_metrics()
   - 把所有 case 的结果聚合成 run 级指标
   - 计算通过率、按 case_type/difficulty 维度统计、错误类型分布、延迟分位数等

【设计决策】
- 权重配置在 config.EVAL_WEIGHTS，按 mode/refusal 切换不同权重集
- 总分 = 加权和 / 总权重（自动归一化，权重不必恰好等于 1.0）
"""
from __future__ import annotations

from typing import Dict, List

from app.config import EVAL_WEIGHTS, settings
from app.evaluators.base import EvaluatorResult
from app.models import EvalCase


def select_weight_set(case: EvalCase) -> Dict[str, float]:
    """根据 case 决定使用哪一套权重。

    优先级：
    1. must_refuse → "refusal" 权重集（强调拒答正确性）
    2. mode=agent → "agent" 权重集（强调工具调用）
    3. mode=retrieve → "retrieve" 权重集
    4. 默认 → "rag" 权重集
    """
    if case.must_refuse:
        return EVAL_WEIGHTS["refusal"]
    if case.mode == "agent":
        return EVAL_WEIGHTS["agent"]
    if case.mode == "retrieve":
        return EVAL_WEIGHTS["retrieve"]
    return EVAL_WEIGHTS["rag"]


def compute_overall_score(
    case: EvalCase, evaluator_results: List[EvaluatorResult]
) -> Dict[str, object]:
    """单条 case 的总分计算。

    返回结构：
        {
          "overall_score": float,
          "weights": {evaluator_name: weight, ...},
          "scores": {evaluator_name: score, ...},
          "passed": bool,
          "evaluator_results": {evaluator_name: detail_dict, ...}
        }
    """
    weights = select_weight_set(case)

    # 把 evaluator_results 拆成两个 dict：分数 + 完整详情
    scores_by_name: Dict[str, float] = {}
    detailed: Dict[str, dict] = {}
    for er in evaluator_results:
        scores_by_name[er.name] = float(er.score)
        detailed[er.name] = er.to_dict()

    # ---- 加权计算 ----
    used_weights: Dict[str, float] = {}
    weighted_sum = 0.0
    total_weight = 0.0
    for ev_name, w in weights.items():
        if ev_name in scores_by_name:
            # 只对实际跑了的 evaluator 求和
            # 这样如果某个 evaluator 异常没跑，不会让总分 = 0
            used_weights[ev_name] = w
            weighted_sum += scores_by_name[ev_name] * w
            total_weight += w

    # 归一化（除以实际使用的总权重，而不是固定 1.0）
    overall = weighted_sum / total_weight if total_weight > 0 else 0.0
    overall = max(0.0, min(1.0, overall))

    # ---- 通过判定 ----
    passed = overall >= settings.pass_score_threshold
    # 强制规则：调用失败的 case 必须不通过（即使分数侥幸过线）
    latency_res = next((er for er in evaluator_results if er.name == "latency"), None)
    if latency_res and latency_res.details.get("success") is False:
        passed = False

    return {
        "overall_score": round(overall, 4),
        "weights": used_weights,
        "scores": {k: round(v, 4) for k, v in scores_by_name.items()},
        "passed": passed,
        "evaluator_results": detailed,
    }


def aggregate_run_metrics(results: List[dict]) -> Dict[str, object]:
    """整个 run 的聚合统计。

    输入：list of dict（每个 dict 来自 _result_to_dict() 的扁平化）
    输出：丰富的 run-level 指标

    包含：
    - 平均分 / 通过率
    - 按 case_type / difficulty 切片统计
    - 错误类型分布
    - 各 evaluator 平均分 / min / max
    - 拒答 / 工具调用 / 引用 准确率
    - 延迟分位数（P50/P90/P99）
    """
    if not results:
        # 空 run 的兜底返回
        return {
            "total_cases": 0,
            "success_cases": 0,
            "failed_cases": 0,
            "avg_overall_score": 0.0,
            "avg_latency_ms": 0.0,
            "pass_rate": 0.0,
        }

    total = len(results)
    success_n = sum(1 for r in results if r.get("success", True))
    pass_n = sum(1 for r in results if r.get("passed"))
    avg_score = sum(r.get("overall_score", 0.0) for r in results) / total
    avg_latency = sum(r.get("latency_ms", 0.0) for r in results) / total

    # ====== 按 case_type 维度 ======
    by_case_type: Dict[str, dict] = {}
    for r in results:
        ct = r.get("case_type", "unknown")
        # setdefault：若 key 不存在则创建并返回；存在则直接返回
        slot = by_case_type.setdefault(ct, {"count": 0, "score_sum": 0.0, "pass": 0})
        slot["count"] += 1
        slot["score_sum"] += r.get("overall_score", 0.0)
        if r.get("passed"):
            slot["pass"] += 1
    case_type_summary = {
        ct: {
            "count": slot["count"],
            "avg_score": round(slot["score_sum"] / slot["count"], 4) if slot["count"] else 0.0,
            "pass_rate": round(slot["pass"] / slot["count"], 4) if slot["count"] else 0.0,
        }
        for ct, slot in by_case_type.items()
    }

    # ====== 按 difficulty 维度 ======
    by_diff: Dict[str, dict] = {}
    for r in results:
        d = r.get("difficulty", "medium")
        slot = by_diff.setdefault(d, {"count": 0, "score_sum": 0.0, "pass": 0})
        slot["count"] += 1
        slot["score_sum"] += r.get("overall_score", 0.0)
        if r.get("passed"):
            slot["pass"] += 1
    difficulty_summary = {
        d: {
            "count": slot["count"],
            "avg_score": round(slot["score_sum"] / slot["count"], 4) if slot["count"] else 0.0,
            "pass_rate": round(slot["pass"] / slot["count"], 4) if slot["count"] else 0.0,
        }
        for d, slot in by_diff.items()
    }

    # ====== 错误类型分布 ======
    error_types: Dict[str, int] = {}
    for r in results:
        et = r.get("error_type") or ""
        if et:
            error_types[et] = error_types.get(et, 0) + 1

    # ====== 各 evaluator 平均/min/max（用于雷达图）======
    metric_sums: Dict[str, list] = {}
    for r in results:
        scores = r.get("scores", {}) or {}
        for k, v in scores.items():
            metric_sums.setdefault(k, []).append(float(v))
    metric_summary = {
        k: {
            "avg": round(sum(vs) / len(vs), 4) if vs else 0.0,
            "min": round(min(vs), 4) if vs else 0.0,
            "max": round(max(vs), 4) if vs else 0.0,
            "count": len(vs),
        }
        for k, vs in metric_sums.items()
    }

    # ====== 拒答准确率 ======
    refusal_total = sum(1 for r in results if r.get("must_refuse"))
    refusal_correct = sum(
        1 for r in results if r.get("must_refuse") and r.get("refused")
    )
    # 没拒答样本时返回 None，前端显示 "N/A"
    refusal_acc = refusal_correct / refusal_total if refusal_total else None

    # ====== 工具调用准确率（仅有 expected_tool 的样本）======
    tool_total = sum(1 for r in results if r.get("expected_tool"))
    tool_correct = sum(
        1
        for r in results
        if r.get("expected_tool")
        and r.get("expected_tool", "").lower() in (r.get("target_tool_name") or "").lower()
    )
    tool_acc = tool_correct / tool_total if tool_total else None

    # ====== 引用准确率（仅有 expected_source 的样本）======
    citation_total = sum(1 for r in results if r.get("expected_source"))
    citation_correct = 0
    for r in results:
        if r.get("expected_source"):
            scores = r.get("scores", {}) or {}
            cit_score = float(scores.get("citation", 0.0))
            if cit_score >= settings.pass_score_threshold:
                citation_correct += 1
    citation_acc = citation_correct / citation_total if citation_total else None

    # ====== 延迟分位数 ======
    # 排序后按百分位取值（简易版，无插值）
    latencies = sorted([r.get("latency_ms", 0.0) for r in results])

    def _percentile(arr, p):
        """简易百分位计算：取索引对应的元素。"""
        if not arr:
            return 0.0
        idx = int(round((len(arr) - 1) * p))
        return round(arr[idx], 2)

    latency_summary = {
        "avg_ms": round(avg_latency, 2),
        "p50_ms": _percentile(latencies, 0.5),
        "p90_ms": _percentile(latencies, 0.9),
        "p99_ms": _percentile(latencies, 0.99),
        "max_ms": round(max(latencies), 2) if latencies else 0.0,
    }

    return {
        "total_cases": total,
        "success_cases": success_n,
        "failed_cases": total - success_n,
        "avg_overall_score": round(avg_score, 4),
        "pass_count": pass_n,
        "pass_rate": round(pass_n / total, 4) if total else 0.0,
        "avg_latency_ms": round(avg_latency, 2),
        "latency_summary": latency_summary,
        "case_type_summary": case_type_summary,
        "difficulty_summary": difficulty_summary,
        "metric_summary": metric_summary,
        "error_type_distribution": error_types,
        "refusal_accuracy": refusal_acc,
        "tool_call_accuracy": tool_acc,
        "citation_accuracy": citation_acc,
    }
