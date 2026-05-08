"""Dataset 相关 API。

【接口列表】
- GET  /api/datasets             列出所有数据集
- POST /api/datasets/upload      上传 CSV/JSON/JSONL
- GET  /api/datasets/{id}        获取数据集详情
- GET  /api/datasets/{id}/cases  列出数据集下所有样本

【FastAPI 关键点】
- File / Form：分别接收文件和表单字段（multipart/form-data 同时携带）
- Depends(get_db)：依赖注入，每次请求自动开 / 关 DB session
- HTTPException：抛业务异常，FastAPI 自动转成 JSON 错误响应
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import (
    DatasetOut,
    DatasetUploadResponse,
    EvalCaseOut,
)
from app.services import dataset_service

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("", response_model=List[DatasetOut])
def api_list_datasets(db: Session = Depends(get_db)) -> List[DatasetOut]:
    """GET /api/datasets → 列出所有数据集（按创建时间倒序）。"""
    items = dataset_service.list_datasets(db)
    # ORM 对象 → Pydantic Schema（依赖 ConfigDict(from_attributes=True)）
    return [DatasetOut.model_validate(it) for it in items]


@router.post("/upload", response_model=DatasetUploadResponse)
async def api_upload_dataset(
    # File(...) 表示必填文件参数
    file: UploadFile = File(..., description="CSV 或 JSON 评测数据集文件"),
    # Form(default=None) 是可选表单字段
    name: Optional[str] = Form(default=None, description="数据集名称，默认使用文件名"),
    description: str = Form(default="", description="数据集描述"),
    db: Session = Depends(get_db),
) -> DatasetUploadResponse:
    """POST /api/datasets/upload → 上传评测数据集。

    multipart/form-data 格式：
    - file：CSV / JSON / JSONL 文件
    - name：可选，留空则用文件名
    - description：可选，备注
    """
    if file.filename is None:
        raise HTTPException(status_code=400, detail="文件名缺失")

    # 用 Path 提取后缀（.csv / .json / .jsonl）
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".csv", ".json", ".jsonl"):
        raise HTTPException(status_code=400, detail="仅支持 .csv / .json / .jsonl 文件")

    # await：UploadFile.read() 是协程
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="文件为空")

    # 默认名 = 文件名（去掉后缀）
    base_name = (name or Path(file.filename).stem or "dataset").strip()

    # 先把文件存盘（便于后续重新解析或下载）
    file_path = dataset_service.save_uploaded_file(base_name, content, suffix)

    # 解析 + 入库
    try:
        ds = dataset_service.import_dataset_from_file(
            db=db, name=base_name, description=description, file_path=file_path
        )
    except Exception as e:  # noqa: BLE001
        # 解析失败时给前端清晰的错误信息（而不是一个 500）
        raise HTTPException(status_code=400, detail=f"数据集解析失败：{e}")

    return DatasetUploadResponse(
        dataset=DatasetOut.model_validate(ds),
        inserted_cases=ds.case_count,
        message=f"导入成功：{ds.case_count} 条样本",
    )


@router.get("/{dataset_id}", response_model=DatasetOut)
def api_get_dataset(dataset_id: int, db: Session = Depends(get_db)) -> DatasetOut:
    """GET /api/datasets/{id} → 获取数据集详情。

    路径参数 {dataset_id} 自动转 int（FastAPI 类型注解魔法）。
    """
    ds = dataset_service.get_dataset(db, dataset_id)
    if ds is None:
        # 404 + 中文提示，前端可直接展示
        raise HTTPException(status_code=404, detail="数据集不存在")
    return DatasetOut.model_validate(ds)


@router.get("/{dataset_id}/cases", response_model=List[EvalCaseOut])
def api_list_cases(dataset_id: int, db: Session = Depends(get_db)) -> List[EvalCaseOut]:
    """GET /api/datasets/{id}/cases → 列出该数据集的所有样本。"""
    ds = dataset_service.get_dataset(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="数据集不存在")
    cases = dataset_service.list_cases(db, dataset_id)
    return [EvalCaseOut.model_validate(c) for c in cases]
