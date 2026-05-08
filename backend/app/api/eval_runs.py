"""EvalRun 相关 API：创建评测任务、查看结果、回归对比。

【路由顺序的坑】
FastAPI 按声明顺序匹配路由。/{run_id} 必须放在 /compare 之后，
否则 GET /api/eval-runs/compare?... 会被当作 run_id="compare"。

【后台执行】
- 创建评测任务后立刻返回（不阻塞 HTTP 请求）
- BackgroundTasks 在响应发送后再执行评测
- 后台任务里需要新建独立的 SessionLocal（不能复用请求的 session）
"""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal, get_db
from app.models import EvalCase, EvalResult, EvalRun
from app.schemas import (
    EvalResultOut,
    EvalRunCreate,
    EvalRunOut,
    RegressionCompareOut,
)
from app.services.eval_runner import EvalRunner
from app.services.regression_service import compare_runs
from app.services.report_service import build_run_summary
from app.utils.logger import logger

router = APIRouter(prefix="/api/eval-runs", tags=["eval_runs"])


def _execute_run_in_background(run_id: int, target_base_url: str, enable_judge):
    """后台线程中重新打开 DB session 执行 run。

    为什么要新建 SessionLocal()？
    - HTTP 请求结束时，原 session 已被 get_db 的 finally 关闭
    - 后台任务在请求之后执行，必须有自己的 session
    - 否则会报 "This Session's transaction has been rolled back"
    """
    db = SessionLocal()
    try:
        run = db.get(EvalRun, run_id)
        if run is None:
            logger.error(f"后台执行：找不到 run_id={run_id}")
            return

        runner = EvalRunner(
            db=db, target_base_url=target_base_url, enable_judge=enable_judge
        )
        try:
            runner.execute_run(run)
        except Exception as e:  # noqa: BLE001
            # 总入口失败：把状态置为 failed 让前端能看到
            logger.exception(f"后台执行 run_id={run_id} 失败")
            run.status = "failed"
            run.error_message = f"{type(e).__name__}: {e}"
            db.commit()
    finally:
        db.close()


# =====================================================================
# 列表 / 创建
# =====================================================================
@router.get("", response_model=List[EvalRunOut])
def api_list_runs(db: Session = Depends(get_db)) -> List[EvalRunOut]:
    """GET /api/eval-runs → 列出所有评测任务（按创建时间倒序）。"""
    runs = db.query(EvalRun).order_by(EvalRun.created_at.desc()).all()
    return [EvalRunOut.model_validate(r) for r in runs]


@router.post("", response_model=EvalRunOut)
def api_create_run(
    payload: EvalRunCreate,
    background_tasks: BackgroundTasks,  # FastAPI 注入的后台任务管理器
    db: Session = Depends(get_db),
) -> EvalRunOut:
    """POST /api/eval-runs → 创建评测任务并后台执行。

    返回时 run.status 仍是 pending，前端需要轮询 /{run_id} 看进度。
    """
    target_base_url = (payload.target_base_url or settings.default_target_base_url).rstrip("/")
    runner = EvalRunner(
        db=db, target_base_url=target_base_url, enable_judge=payload.enable_judge
    )
    try:
        run = runner.create_run(
            name=payload.name,
            dataset_id=payload.dataset_id,
            target_base_url=target_base_url,
            target_version=payload.target_version or "",
            run_config={
                "mode": payload.mode or "mixed",
                "enable_judge": payload.enable_judge,
            },
        )
    except Exception as e:  # noqa: BLE001
        # dataset_id 不存在等可控错误
        raise HTTPException(status_code=400, detail=str(e))

    # 把执行任务推到后台（响应发送完毕后才执行）
    background_tasks.add_task(
        _execute_run_in_background,
        run.id,
        target_base_url,
        payload.enable_judge,
    )
    return EvalRunOut.model_validate(run)


# =====================================================================
# 回归对比（必须放在 /{run_id} 之前！）
# =====================================================================
@router.get("/compare", response_model=RegressionCompareOut)
def api_compare(
    # Query(...) 显式声明为查询参数，会出现在 OpenAPI 文档
    baseline_run_id: int = Query(...),
    current_run_id: int = Query(...),
    db: Session = Depends(get_db),
) -> RegressionCompareOut:
    """GET /api/eval-runs/compare?baseline_run_id=A&current_run_id=B → 比较两个 run。"""
    try:
        data = compare_runs(db, baseline_run_id, current_run_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    # 用 ** 解包字典构造 Schema
    return RegressionCompareOut(
        baseline_run_id=data["baseline_run_id"],
        current_run_id=data["current_run_id"],
        baseline_score=data["baseline_score"],
        current_score=data["current_score"],
        delta=data["delta"],
        improved_cases=data["improved_cases"],
        regressed_cases=data["regressed_cases"],
        unchanged_cases_count=data["unchanged_cases_count"],
        metric_deltas=data["metric_deltas"],
        error_type_changes=data["error_type_changes"],
        conclusion=data["conclusion"],
    )


# =====================================================================
# 单条 run 操作
# =====================================================================
@router.get("/{run_id}", response_model=EvalRunOut)
def api_get_run(run_id: int, db: Session = Depends(get_db)) -> EvalRunOut:
    """GET /api/eval-runs/{run_id} → 获取 run 详情（前端轮询用）。"""
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="评测任务不存在")
    return EvalRunOut.model_validate(run)


@router.get("/{run_id}/results", response_model=List[EvalResultOut])
def api_get_results(
    run_id: int,
    only_failed: bool = Query(default=False),  # ?only_failed=true 只看失败样本
    db: Session = Depends(get_db),
) -> List[EvalResultOut]:
    """GET /api/eval-runs/{run_id}/results → 获取该 run 的所有评测结果。"""
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="评测任务不存在")
    q = db.query(EvalResult).filter(EvalResult.run_id == run_id)
    if only_failed:
        q = q.filter(EvalResult.passed.is_(False))
    rows = q.order_by(EvalResult.id.asc()).all()
    return [EvalResultOut.model_validate(r) for r in rows]


@router.get("/{run_id}/report")
def api_get_report(run_id: int, db: Session = Depends(get_db)) -> dict:
    """GET /api/eval-runs/{run_id}/report → 返回 run 的完整 summary。

    注意：返回的是动态构建的 summary（基于实时 EvalResult），
    不是 reports 表里的快照。这样数据始终最新。
    """
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="评测任务不存在")
    summary = build_run_summary(db, run_id)
    # 去掉超大的 rows 字段，避免 HTTP 响应过大；前端展示足以用 bad_cases
    light = dict(summary)
    light["row_count"] = len(light.get("rows", []))
    light.pop("rows", None)
    return light


@router.delete("/{run_id}", status_code=204)
def api_delete_run(run_id: int, db: Session = Depends(get_db)) -> None:
    """DELETE /api/eval-runs/{run_id} → 删除一个 run（含所有结果和报告）。

    级联删除靠 cascade="all, delete-orphan"（在 models.py 里声明）。
    """
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="评测任务不存在")
    db.delete(run)
    db.commit()
    # 204 No Content：成功但没有响应体
    return None
