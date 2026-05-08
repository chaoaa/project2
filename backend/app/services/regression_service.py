"""回归对比服务：比较两个 EvalRun。

【为什么需要】
模型迭代的常见场景：
- 改了 prompt：是变好了还是变坏了？
- 换了检索策略：哪些 case 受益，哪些 case 受损？
- 升级到新模型：整体提升的代价是什么？

肉眼对比两份报告几乎不可能。回归对比自动算出：
- 总分变化 delta
- 由错变对（improved）：上一版错、这一版对的样本
- 由对变错（regressed）：上一版对、这一版错的样本（关键退化！）
- 分数下降超过 0.2 的 sharp_drops（即使两版都"通过"，下降太多也值得关注）
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from sqlalchemy.orm import Session

from app.models import EvalCase, EvalResult, EvalRun
from app.utils.json_utils import safe_loads


def _index_results(db: Session, run_id: int) -> Dict[str, EvalResult]:
    """把 run 的所有结果按 case_id 索引（O(1) 查找）。"""
    rows = db.query(EvalResult).filter(EvalResult.run_id == run_id).all()
    return {r.case_id: r for r in rows}


def _avg_metric_scores(results: List[EvalResult]) -> Dict[str, float]:
    """计算每个 evaluator 的平均分。

    用于"哪个评估维度退步了"的归因。
    """
    sums: Dict[str, list] = {}
    for r in results:
        scores = (safe_loads(r.scores_json, {}) or {}).get("scores", {}) or {}
        for k, v in scores.items():
            sums.setdefault(k, []).append(float(v))
    return {k: round(sum(vs) / len(vs), 4) if vs else 0.0 for k, vs in sums.items()}


def _error_type_count(results: List[EvalResult]) -> Dict[str, int]:
    """各 error_type 的样本数量。"""
    counter: Dict[str, int] = {}
    for r in results:
        et = r.error_type or ""
        if et:
            counter[et] = counter.get(et, 0) + 1
    return counter


def compare_runs(db: Session, baseline_run_id: int, current_run_id: int) -> Dict[str, Any]:
    """比较两个 run。

    要求：两个 run 应基于同一份 dataset，否则对比意义不大。
    （本函数不强制校验，但会按 case_id 取交集，无关 case 自动忽略。）
    """
    base_run = db.get(EvalRun, baseline_run_id)
    cur_run = db.get(EvalRun, current_run_id)
    if base_run is None or cur_run is None:
        raise ValueError("baseline_run 或 current_run 不存在")

    base_results = db.query(EvalResult).filter(EvalResult.run_id == baseline_run_id).all()
    cur_results = db.query(EvalResult).filter(EvalResult.run_id == current_run_id).all()

    # 按 case_id 索引
    base_idx = {r.case_id: r for r in base_results}
    cur_idx = {r.case_id: r for r in cur_results}

    # ====== 总分对比 ======
    base_score = base_run.overall_score
    cur_score = cur_run.overall_score
    delta = round(cur_score - base_score, 4)  # 正数 = 提升

    # ====== 单个样本对比 ======
    # 取两个 run 中都存在的 case_id（交集）
    common_keys = set(base_idx.keys()) & set(cur_idx.keys())

    improved_cases: List[Dict[str, Any]] = []   # 由错变对
    regressed_cases: List[Dict[str, Any]] = []  # 由对变错（关键退化）
    sharp_drops: List[Dict[str, Any]] = []      # 分数下降 ≥ 0.2
    unchanged = 0

    for cid in common_keys:
        b = base_idx[cid]
        c = cur_idx[cid]
        d = round(c.overall_score - b.overall_score, 4)

        # 由错变对
        if (not b.passed) and c.passed:
            improved_cases.append(
                {
                    "case_id": cid,
                    "question": c.question,
                    "baseline_score": b.overall_score,
                    "current_score": c.overall_score,
                    "delta": d,
                    "baseline_error_type": b.error_type or "",
                    "current_error_type": c.error_type or "",
                }
            )
        # 由对变错（这个最关键，是退化警报）
        elif b.passed and (not c.passed):
            regressed_cases.append(
                {
                    "case_id": cid,
                    "question": c.question,
                    "baseline_score": b.overall_score,
                    "current_score": c.overall_score,
                    "delta": d,
                    "baseline_error_type": b.error_type or "",
                    "current_error_type": c.error_type or "",
                }
            )
        else:
            unchanged += 1

        # 急剧下降（即使没改变 passed，下降太多也值得关注）
        if d <= -0.2:
            sharp_drops.append(
                {
                    "case_id": cid,
                    "question": c.question,
                    "baseline_score": b.overall_score,
                    "current_score": c.overall_score,
                    "delta": d,
                    "baseline_error_type": b.error_type or "",
                    "current_error_type": c.error_type or "",
                }
            )

    # ====== 各维度平均分对比 ======
    base_metrics = _avg_metric_scores(base_results)
    cur_metrics = _avg_metric_scores(cur_results)
    metric_keys = set(base_metrics.keys()) | set(cur_metrics.keys())
    metric_deltas = {
        k: round(cur_metrics.get(k, 0.0) - base_metrics.get(k, 0.0), 4) for k in metric_keys
    }

    # ====== 错误类型变化 ======
    base_err = _error_type_count(base_results)
    cur_err = _error_type_count(cur_results)
    err_keys = set(base_err.keys()) | set(cur_err.keys())
    error_changes = {
        k: {
            "baseline": base_err.get(k, 0),
            "current": cur_err.get(k, 0),
            "delta": cur_err.get(k, 0) - base_err.get(k, 0),
        }
        for k in err_keys
    }

    # ====== 文字结论 ======
    if delta > 0.05:
        conclusion = f"current 优于 baseline，整体分数提升 {delta:+.3f}"
    elif delta < -0.05:
        conclusion = f"current 劣于 baseline，整体分数下降 {delta:+.3f}"
    else:
        conclusion = f"两个版本整体表现相当（delta={delta:+.3f}）"
    # 即使总分没退，单条退化也要警告
    if regressed_cases:
        conclusion += f"；发现 {len(regressed_cases)} 个由对变错的样本"
    if sharp_drops:
        conclusion += f"；{len(sharp_drops)} 个样本分数下降超过 0.2"

    return {
        "baseline_run_id": base_run.id,
        "current_run_id": cur_run.id,
        "baseline_run_name": base_run.name,
        "current_run_name": cur_run.name,
        "baseline_score": round(base_score, 4),
        "current_score": round(cur_score, 4),
        "delta": delta,
        "improved_cases": improved_cases,
        "regressed_cases": regressed_cases,
        "sharp_drops": sharp_drops,
        "unchanged_cases_count": unchanged,
        "metric_deltas": metric_deltas,
        "baseline_metrics": base_metrics,
        "current_metrics": cur_metrics,
        "error_type_changes": error_changes,
        "conclusion": conclusion,
    }
