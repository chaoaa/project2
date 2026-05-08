"""Dataset 服务：导入 CSV / JSON、查询、统计。

【职责】
1. 解析 CSV / JSON / JSONL 格式的评测数据集
2. 字段归一化：补齐默认值、类型转换、必填校验
3. 落库：把数据集元数据 + 所有样本一次写入

【鲁棒性设计】
- 数据集名称冲突：自动加 _2 / _3 后缀
- expected_tool_args 既支持 dict（JSON）又支持 JSON 字符串（CSV）
- must_refuse 字段支持多种"真值表达"：true / 1 / yes / 是
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy.orm import Session

from app.config import get_datasets_dir
from app.models import Dataset, EvalCase
from app.utils.json_utils import safe_dumps
from app.utils.logger import logger


# 数据集中所有可识别的字段（缺失时使用默认值）
REQUIRED_OPTIONAL_FIELDS = [
    "case_id",
    "question",
    "case_type",
    "difficulty",
    "mode",
    "expected_answer",
    "expected_keywords",
    "expected_source",
    "golden_context",
    "expected_tool",
    "expected_tool_args",
    "must_refuse",
    "rubric",
    "tags",
]


def _coerce_bool(val: Any) -> bool:
    """支持 CSV 中 must_refuse 字段的多种"真值"表达。

    示例真值：true / 1 / yes / y / 是
    其它（包括空、false、0）都视为 False。
    """
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    return s in ("true", "1", "yes", "y", "是")


def _normalize_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """补齐字段并做基础校验。

    CSV/JSON 解析得到的原始 dict → 标准化为可入库的 dict。
    """
    out = {}
    for k in REQUIRED_OPTIONAL_FIELDS:
        v = rec.get(k, "")
        if v is None:
            v = ""
        if k == "must_refuse":
            v = _coerce_bool(v)
        else:
            # 全部转字符串，避免数据库里出现 int/float 混类型
            v = str(v).strip()
        out[k] = v

    # ---- 必填校验 ----
    if not out["case_id"]:
        raise ValueError("case_id 不可为空")
    if not out["question"]:
        raise ValueError(f"case_id={out['case_id']} 的 question 不可为空")
    if not out["mode"]:
        out["mode"] = "rag"  # 默认 rag
    if out["mode"] not in ("rag", "agent", "retrieve"):
        raise ValueError(f"case_id={out['case_id']} 的 mode 必须是 rag / agent / retrieve")
    if not out["case_type"]:
        out["case_type"] = "fact_qa"
    if not out["difficulty"]:
        out["difficulty"] = "medium"

    # ---- expected_tool_args 兼容（JSON 文件中可能是 dict）----
    # 关键设计：
    # 1. 上面 str() 转换会把 dict 变成 "{'student_id': 'xxx'}" 这种 Python repr 格式（非合法 JSON）
    # 2. 所以这里用原始 rec.get() 重新取一次，遇到 dict/list 重新序列化为 JSON 字符串
    tool_args_raw = rec.get("expected_tool_args")
    if isinstance(tool_args_raw, (dict, list)):
        out["expected_tool_args"] = json.dumps(tool_args_raw, ensure_ascii=False)
    return out


# ============================================================
# 文件解析
# ============================================================
def parse_csv(file_path: Path) -> List[Dict[str, Any]]:
    """解析 CSV 文件。

    keep_default_na=False：把空字段读成 ""，避免 NaN 引发的判断异常
    encoding="utf-8-sig"：自动处理 Excel 保存 CSV 时附加的 BOM
    dtype=str：所有列按字符串读取
    """
    df = pd.read_csv(file_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    records = df.to_dict(orient="records")
    return [_normalize_record(r) for r in records]


def parse_json(file_path: Path) -> List[Dict[str, Any]]:
    """解析 JSON 数组（必须是顶层为 list）。"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("JSON 文件必须是评测样本数组")
    return [_normalize_record(r) for r in data]


def parse_dataset_file(file_path: Path) -> List[Dict[str, Any]]:
    """统一入口：根据文件后缀派发到具体解析器。"""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return parse_csv(file_path)
    if suffix in (".json", ".jsonl"):
        if suffix == ".jsonl":
            # JSONL：每行一个 JSON 对象（适合大数据集）
            records = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(_normalize_record(json.loads(line)))
            return records
        return parse_json(file_path)
    raise ValueError(f"不支持的文件类型：{suffix}")


# ============================================================
# 数据库操作
# ============================================================
def create_dataset_with_cases(
    db: Session,
    name: str,
    description: str,
    file_path: Optional[str],
    records: List[Dict[str, Any]],
) -> Dataset:
    """把数据集+样本一次写入数据库。

    重名处理：自动加 _2 / _3 后缀，避免 unique 约束冲突。
    """
    if not records:
        raise ValueError("评测数据集为空")

    # ---- 重名检测与重命名 ----
    existing = db.query(Dataset).filter_by(name=name).first()
    if existing is not None:
        base = name
        idx = 2
        while db.query(Dataset).filter_by(name=f"{base}_{idx}").first() is not None:
            idx += 1
        name = f"{base}_{idx}"
        logger.info(f"数据集名称冲突，自动重命名为：{name}")

    # ---- 创建 Dataset 记录 ----
    ds = Dataset(
        name=name,
        description=description or "",
        file_path=file_path or "",
        case_count=len(records),
    )
    db.add(ds)
    db.flush()  # 拿到 ds.id（不 commit，与 cases 一起入库）

    # ---- 批量创建 EvalCase 记录 ----
    cases = [
        EvalCase(
            dataset_id=ds.id,
            case_id=r["case_id"],
            question=r["question"],
            case_type=r["case_type"],
            difficulty=r["difficulty"],
            mode=r["mode"],
            expected_answer=r["expected_answer"],
            expected_keywords=r["expected_keywords"],
            expected_source=r["expected_source"],
            golden_context=r["golden_context"],
            expected_tool=r["expected_tool"],
            expected_tool_args=r["expected_tool_args"],
            must_refuse=bool(r["must_refuse"]),
            rubric=r["rubric"],
            tags=r["tags"],
        )
        for r in records
    ]
    db.add_all(cases)
    db.commit()
    db.refresh(ds)
    return ds


def save_uploaded_file(name: str, content: bytes, suffix: str) -> Path:
    """把上传的文件持久化到 storage/datasets。

    safe_name 处理：替换文件名中的特殊字符为 _，防止路径注入。
    """
    safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    file_path = get_datasets_dir() / f"{safe_name}{suffix}"
    with open(file_path, "wb") as f:
        f.write(content)
    return file_path


def import_dataset_from_file(
    db: Session,
    name: str,
    description: str,
    file_path: Path,
) -> Dataset:
    """组合操作：解析文件 → 入库。"""
    records = parse_dataset_file(file_path)
    return create_dataset_with_cases(
        db=db,
        name=name,
        description=description,
        file_path=str(file_path),
        records=records,
    )


def list_datasets(db: Session) -> List[Dataset]:
    """列出所有数据集（按创建时间倒序）。"""
    return db.query(Dataset).order_by(Dataset.created_at.desc()).all()


def get_dataset(db: Session, dataset_id: int) -> Optional[Dataset]:
    """根据 ID 查询数据集。"""
    return db.get(Dataset, dataset_id)


def list_cases(db: Session, dataset_id: int) -> List[EvalCase]:
    """列出某数据集下的所有样本（按 ID 升序，保持 CSV 中的顺序）。"""
    return (
        db.query(EvalCase)
        .filter(EvalCase.dataset_id == dataset_id)
        .order_by(EvalCase.id.asc())
        .all()
    )


# 显式声明对外导出（便于 IDE 提示）
__all__ = [
    "parse_dataset_file",
    "create_dataset_with_cases",
    "save_uploaded_file",
    "import_dataset_from_file",
    "list_datasets",
    "get_dataset",
    "list_cases",
    "safe_dumps",
]
