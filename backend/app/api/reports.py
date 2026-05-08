"""报告下载 API。

【接口列表】
- GET  /api/reports/{run_id}/download/json   下载 JSON 报告
- GET  /api/reports/{run_id}/download/excel  下载 Excel 报告
- POST /api/reports/{run_id}/regenerate      强制重新生成报告

【FileResponse】
FastAPI 的文件响应，自动设置 Content-Disposition 让浏览器触发下载。
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import EvalRun
from app.services.report_service import generate_report, get_latest_report

router = APIRouter(prefix="/api/reports", tags=["reports"])


def _get_or_generate(db: Session, run_id: int):
    """如果还没有报告就立即生成。

    主要用于这种情况：
    - 评测任务完成后自动生成报告失败（磁盘满 / openpyxl 缺失等）
    - 用户点下载时再尝试生成一次（优雅降级）
    """
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="评测任务不存在")
    rep = get_latest_report(db, run_id)
    if rep is None:
        rep = generate_report(db, run_id)
    return rep


@router.get("/{run_id}/download/json")
def download_json(run_id: int, db: Session = Depends(get_db)) -> FileResponse:
    """GET /api/reports/{run_id}/download/json → 下载 JSON 报告。"""
    rep = _get_or_generate(db, run_id)
    p = Path(rep.report_path_json or "")

    # 文件可能被外部删除（用户清理了 storage 目录）→ 重新生成
    if not p.exists():
        rep = generate_report(db, run_id)
        p = Path(rep.report_path_json or "")
    if not p.exists():
        raise HTTPException(status_code=404, detail="JSON 报告不可用")

    return FileResponse(
        path=str(p),
        filename=p.name,                     # 浏览器下载时显示的文件名
        media_type="application/json",
    )


@router.get("/{run_id}/download/excel")
def download_excel(run_id: int, db: Session = Depends(get_db)) -> FileResponse:
    """GET /api/reports/{run_id}/download/excel → 下载 Excel 报告。"""
    rep = _get_or_generate(db, run_id)
    p = Path(rep.report_path_excel or "")
    if not p.exists():
        rep = generate_report(db, run_id)
        p = Path(rep.report_path_excel or "")
    if not p.exists():
        raise HTTPException(status_code=404, detail="Excel 报告不可用")
    return FileResponse(
        path=str(p),
        filename=p.name,
        # Excel MIME 类型（这串很长但是标准）
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@router.post("/{run_id}/regenerate")
def regenerate(run_id: int, db: Session = Depends(get_db)) -> dict:
    """POST /api/reports/{run_id}/regenerate → 强制重新生成报告。

    场景：评测任务执行后又往数据库里插了新结果 / 改了模板，
    需要重新生成报告。
    """
    rep = generate_report(db, run_id)
    return {
        "report_id": rep.id,
        "report_path_json": rep.report_path_json,
        "report_path_excel": rep.report_path_excel,
    }
