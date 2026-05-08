"""报告生成服务：JSON + Excel。

【两种报告的差异】
- JSON：精简版（只含必要字段），适合自动化处理 / API 返回
- Excel：完整版（7 个 Sheet），适合人工查看 / 给老板汇报

【Excel 7 个 Sheet】
1. Summary：总体一页纸（核心指标）
2. Metric_Summary：各 evaluator 的 avg/min/max
3. Case_Results：每条 case 的关键字段
4. Bad_Cases：低分样本（已排序）
5. Error_Distribution：错误类型分布
6. Latency：延迟分位数
7. Raw_Scores：原始分数矩阵（每条 case × 每个 evaluator）
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy.orm import Session

from app.config import get_reports_dir, settings
from app.models import Dataset, EvalCase, EvalResult, EvalRun, Report
from app.services.metric_service import aggregate_run_metrics
from app.utils.json_utils import safe_dumps, safe_loads
from app.utils.logger import logger


def _result_to_dict(r: EvalResult, case_index: Dict[str, EvalCase]) -> Dict[str, Any]:
    """把 ORM 结果转成扁平 dict，便于聚合 / Excel 输出。

    case_index：{case_id: EvalCase}，避免每条都查库
    """
    case = case_index.get(r.case_id)
    # scores_json 反序列化（容错：失败返回 {}）
    scores_blob = safe_loads(r.scores_json, {}) or {}
    scores = scores_blob.get("scores", {}) or {}

    return {
        # 基础信息
        "id": r.id,
        "run_id": r.run_id,
        "case_id": r.case_id,
        "question": r.question,
        # 来自 EvalCase 的标注（用于按维度聚合）
        "case_type": case.case_type if case else "",
        "difficulty": case.difficulty if case else "",
        "mode": case.mode if case else "",
        "must_refuse": bool(case.must_refuse) if case else False,
        "expected_answer": case.expected_answer if case else "",
        "expected_keywords": case.expected_keywords if case else "",
        "expected_source": case.expected_source if case else "",
        "expected_tool": case.expected_tool if case else "",
        "tags": case.tags if case else "",
        # 来自 EvalResult 的 trace
        "target_answer": r.target_answer or "",
        "target_citations": r.target_citations or "[]",
        "target_contexts": r.target_contexts or "[]",
        "target_intent": r.target_intent or "",
        "target_tool_name": r.target_tool_name or "",
        "target_tool_result": r.target_tool_result or "{}",
        "target_confidence": r.target_confidence or "",
        "refused": bool(r.refused),
        # 工程指标
        "success": bool(r.success),
        "error_message": r.error_message or "",
        # 评分
        "scores": scores,
        "weights": scores_blob.get("weights", {}),
        "overall_score": float(r.overall_score),
        "passed": bool(r.passed),
        "error_type": r.error_type or "",
        "latency_ms": float(r.latency_ms),
        # 原始 scores_json（前端展开 Bad Case 详情用）
        "scores_json": r.scores_json or "{}",
    }


def _select_bad_cases(rows: List[Dict[str, Any]], limit: int = 20) -> List[Dict[str, Any]]:
    """选低分样本（升序）：分数最低的前 N 条。"""
    sorted_rows = sorted(rows, key=lambda x: x.get("overall_score", 0.0))
    return sorted_rows[:limit]


def _select_best_cases(rows: List[Dict[str, Any]], limit: int = 10) -> List[Dict[str, Any]]:
    """选高分样本（降序）：用作"金本位"参考。"""
    sorted_rows = sorted(rows, key=lambda x: x.get("overall_score", 0.0), reverse=True)
    return sorted_rows[:limit]


def build_run_summary(db: Session, run_id: int) -> Dict[str, Any]:
    """构建 run 的汇总 JSON。

    这个 dict 同时被用于：
    - JSON 报告（精简版）
    - Excel 报告（完整版）
    - API /api/eval-runs/{run_id}/report 返回
    """
    run = db.get(EvalRun, run_id)
    if run is None:
        raise ValueError(f"找不到 run_id={run_id}")
    dataset = db.get(Dataset, run.dataset_id)

    # 一次查出所有 cases，构建索引避免 N+1 查询
    cases = db.query(EvalCase).filter(EvalCase.dataset_id == run.dataset_id).all()
    case_index = {c.case_id: c for c in cases}

    # 一次查出所有 results
    results = db.query(EvalResult).filter(EvalResult.run_id == run.id).all()
    rows = [_result_to_dict(r, case_index) for r in results]

    # 调用 metric_service 聚合
    metrics = aggregate_run_metrics(rows)

    summary = {
        # 基础元信息
        "run_id": run.id,
        "run_name": run.name,
        "dataset_id": run.dataset_id,
        "dataset_name": dataset.name if dataset else "",
        "target_base_url": run.target_base_url,
        "target_version": run.target_version,
        "status": run.status,
        "overall_score": float(run.overall_score),
        "total_cases": run.total_cases,
        "completed_cases": run.completed_cases,
        # ISO 格式时间，前端易解析
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        # 聚合指标（来自 metric_service）
        "metric_summary": metrics.get("metric_summary", {}),
        "case_type_summary": metrics.get("case_type_summary", {}),
        "difficulty_summary": metrics.get("difficulty_summary", {}),
        "error_type_distribution": metrics.get("error_type_distribution", {}),
        "latency_summary": metrics.get("latency_summary", {}),
        "refusal_accuracy": metrics.get("refusal_accuracy"),
        "tool_call_accuracy": metrics.get("tool_call_accuracy"),
        "citation_accuracy": metrics.get("citation_accuracy"),
        "pass_rate": metrics.get("pass_rate"),
        # 阈值（写进报告便于追溯）
        "low_score_threshold": settings.low_score_threshold,
        "pass_score_threshold": settings.pass_score_threshold,
        # 重点 case
        "bad_cases": _select_bad_cases(rows, limit=20),
        "best_cases": _select_best_cases(rows, limit=10),
        # 完整结果（Excel 导出用，JSON 报告会被剔除以减小体积）
        "rows": rows,
    }
    return summary


def _write_excel_report(summary: Dict[str, Any], path: Path) -> None:
    """生成 Excel 报告（7 个 Sheet）。"""
    rows: List[Dict[str, Any]] = summary.get("rows", [])

    # ---- Sheet 1: Summary（垂直格式更适合一页纸展示）----
    summary_sheet_data = {
        "项目": [
            "run_id",
            "run_name",
            "dataset_name",
            "target_version",
            "target_base_url",
            "overall_score",
            "total_cases",
            "pass_count",
            "pass_rate",
            "avg_latency_ms",
            "refusal_accuracy",
            "tool_call_accuracy",
            "citation_accuracy",
        ],
        "值": [
            summary.get("run_id"),
            summary.get("run_name"),
            summary.get("dataset_name"),
            summary.get("target_version"),
            summary.get("target_base_url"),
            summary.get("overall_score"),
            summary.get("total_cases"),
            sum(1 for r in rows if r.get("passed")),
            summary.get("pass_rate"),
            summary.get("latency_summary", {}).get("avg_ms"),
            summary.get("refusal_accuracy"),
            summary.get("tool_call_accuracy"),
            summary.get("citation_accuracy"),
        ],
    }

    # ---- Sheet 2: Metric_Summary（各 evaluator 平均分等）----
    metric_summary = summary.get("metric_summary") or {}
    metric_rows = [
        {
            "metric": k,
            "avg": v.get("avg"),
            "min": v.get("min"),
            "max": v.get("max"),
            "count": v.get("count"),
        }
        for k, v in metric_summary.items()
    ]

    # ---- Sheet 3: Case_Results（每条 case 一行，关键字段）----
    case_results_rows = []
    for r in rows:
        case_results_rows.append(
            {
                "case_id": r.get("case_id"),
                "question": r.get("question"),
                "case_type": r.get("case_type"),
                "difficulty": r.get("difficulty"),
                "mode": r.get("mode"),
                "must_refuse": r.get("must_refuse"),
                # 文本字段截断，避免 Excel 单元格过长
                "target_answer": (r.get("target_answer") or "")[:1000],
                "expected_answer": (r.get("expected_answer") or "")[:600],
                "expected_source": r.get("expected_source"),
                "target_citations": (r.get("target_citations") or "")[:1000],
                "expected_tool": r.get("expected_tool"),
                "target_tool_name": r.get("target_tool_name"),
                "overall_score": r.get("overall_score"),
                "passed": r.get("passed"),
                "error_type": r.get("error_type"),
                "latency_ms": r.get("latency_ms"),
                "success": r.get("success"),
                "error_message": (r.get("error_message") or "")[:500],
            }
        )

    # ---- Sheet 4: Bad_Cases（已排序的低分样本）----
    bad_rows = [
        {
            "case_id": r.get("case_id"),
            "question": r.get("question"),
            "overall_score": r.get("overall_score"),
            "error_type": r.get("error_type"),
            "target_answer": (r.get("target_answer") or "")[:600],
            "expected_answer": (r.get("expected_answer") or "")[:600],
            "scores": json.dumps(r.get("scores") or {}, ensure_ascii=False),
        }
        for r in summary.get("bad_cases", [])
    ]

    # ---- Sheet 5: Error_Distribution ----
    error_dist = summary.get("error_type_distribution") or {}
    error_rows = [{"error_type": k, "count": v} for k, v in error_dist.items()]

    # ---- Sheet 6: Latency ----
    latency_rows = [
        {"metric": k, "value": v}
        for k, v in (summary.get("latency_summary") or {}).items()
    ]

    # ---- Sheet 7: Raw_Scores（每条 case × 每个 evaluator 的分数矩阵）----
    raw_score_rows = []
    for r in rows:
        scores = r.get("scores") or {}
        raw = {"case_id": r.get("case_id")}
        raw.update(scores)
        raw["overall_score"] = r.get("overall_score")
        raw_score_rows.append(raw)

    # 一次性写入所有 Sheet（pandas + openpyxl）
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(summary_sheet_data).to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame(metric_rows).to_excel(writer, sheet_name="Metric_Summary", index=False)
        pd.DataFrame(case_results_rows).to_excel(writer, sheet_name="Case_Results", index=False)
        pd.DataFrame(bad_rows).to_excel(writer, sheet_name="Bad_Cases", index=False)
        pd.DataFrame(error_rows).to_excel(writer, sheet_name="Error_Distribution", index=False)
        pd.DataFrame(latency_rows).to_excel(writer, sheet_name="Latency", index=False)
        pd.DataFrame(raw_score_rows).to_excel(writer, sheet_name="Raw_Scores", index=False)


def _write_json_report(summary: Dict[str, Any], path: Path) -> None:
    """生成 JSON 报告（精简版：只保留前端展示需要的字段）。

    完整 trace 不放进 JSON 报告，避免文件膨胀。需要时去 Excel 看。
    """
    light_summary = dict(summary)  # 浅拷贝
    light_summary["rows"] = [
        {
            k: v
            for k, v in r.items()
            if k
            in {
                "case_id",
                "case_type",
                "difficulty",
                "mode",
                "must_refuse",
                "expected_source",
                "expected_tool",
                "target_tool_name",
                "overall_score",
                "passed",
                "error_type",
                "latency_ms",
                "success",
            }
        }
        for r in summary.get("rows", [])
    ]
    with open(path, "w", encoding="utf-8") as f:
        # default=str 让 datetime 等不可序列化对象转字符串
        json.dump(light_summary, f, ensure_ascii=False, indent=2, default=str)


def generate_report(db: Session, run_id: int) -> Report:
    """生成 JSON + Excel 报告，并写入 reports 表。"""
    summary = build_run_summary(db, run_id)
    # 时间戳后缀，避免文件覆盖
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base_dir = get_reports_dir()
    json_path = base_dir / f"run_{run_id}_{ts}.json"
    excel_path = base_dir / f"run_{run_id}_{ts}.xlsx"

    # 两份报告各自 try：一份失败不影响另一份
    try:
        _write_json_report(summary, json_path)
    except Exception:  # noqa: BLE001
        logger.exception("写 JSON 报告失败")
        json_path = None  # type: ignore

    try:
        _write_excel_report(summary, excel_path)
    except Exception:  # noqa: BLE001
        logger.exception("写 Excel 报告失败")
        excel_path = None  # type: ignore

    # 数据库里只存精简摘要（不存 rows / bad_cases / best_cases）
    persist_summary = {
        k: v
        for k, v in summary.items()
        if k not in ("rows", "bad_cases", "best_cases")
    }
    rep = Report(
        run_id=run_id,
        report_path_json=str(json_path) if json_path else "",
        report_path_excel=str(excel_path) if excel_path else "",
        summary_json=safe_dumps(persist_summary, default="{}"),
    )
    db.add(rep)
    db.commit()
    db.refresh(rep)
    return rep


def get_latest_report(db: Session, run_id: int) -> Optional[Report]:
    """获取该 run 的最新一份报告（一次 run 可生成多份历史报告）。"""
    return (
        db.query(Report)
        .filter(Report.run_id == run_id)
        .order_by(Report.id.desc())
        .first()
    )
