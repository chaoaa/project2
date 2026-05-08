"""Pydantic Schema 定义（API 入参 / 出参）。

【ORM Model vs Pydantic Schema 区别】
- Model（models.py）：数据库表结构，存储用
- Schema（本文件）：HTTP 接口的"数据契约"，传输用

为什么要分两套？
1. 前后端解耦：Schema 暴露什么字段我们说了算（不暴露密码 hash 等敏感字段）
2. 自动校验：FastAPI 利用 Schema 做请求体校验、响应序列化
3. 自动生成 OpenAPI 文档（/docs 页面）

【ConfigDict(from_attributes=True)】
让 Pydantic 能直接从 ORM 对象转换成 Schema：
    DatasetOut.model_validate(dataset_orm_obj)
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


# ============= 基础响应 =============
class HealthResponse(BaseModel):
    """/api/health 接口返回结构。"""

    status: str
    service: str
    version: str
    judge_llm_enabled: bool       # 配置开关是否打开
    judge_llm_configured: bool    # API Key 是否非空


# ============= Dataset 相关 =============
class DatasetOut(BaseModel):
    """数据集列表 / 详情返回结构。"""

    id: int
    name: str
    description: Optional[str] = ""
    file_path: Optional[str] = ""
    case_count: int
    created_at: datetime

    # 允许从 ORM 对象 .model_validate() 转换
    model_config = ConfigDict(from_attributes=True)


class DatasetUploadResponse(BaseModel):
    """上传数据集后的响应。"""

    dataset: DatasetOut
    inserted_cases: int
    message: str


class EvalCaseOut(BaseModel):
    """单条样本展示结构（前端表格用）。"""

    id: int
    dataset_id: int
    case_id: str
    question: str
    case_type: str
    difficulty: str
    mode: str
    expected_answer: Optional[str] = ""
    expected_keywords: Optional[str] = ""
    expected_source: Optional[str] = ""
    golden_context: Optional[str] = ""
    expected_tool: Optional[str] = ""
    expected_tool_args: Optional[str] = ""
    must_refuse: bool
    rubric: Optional[str] = ""
    tags: Optional[str] = ""

    model_config = ConfigDict(from_attributes=True)


# ============= EvalRun 相关 =============
class EvalRunCreate(BaseModel):
    """创建评测任务的请求体。

    Field(...) 表示必填；Field(default=...) 表示可选。
    description 会出现在 OpenAPI 文档里。
    """

    name: str = Field(..., description="评测任务名称")
    dataset_id: int
    target_base_url: Optional[str] = None  # None 时使用 .env 默认值
    target_version: Optional[str] = ""
    mode: Optional[str] = Field(
        default="mixed",
        description="rag / agent / retrieve / mixed (按 case 自身 mode 派发)",
    )
    # None 表示沿用全局 .env 配置；True/False 显式覆盖
    enable_judge: Optional[bool] = None


class EvalRunOut(BaseModel):
    """评测任务列表 / 详情返回结构。"""

    id: int
    name: str
    dataset_id: int
    target_base_url: str
    target_version: str
    run_config: Optional[str] = "{}"
    status: str
    total_cases: int
    completed_cases: int
    overall_score: float
    error_message: Optional[str] = ""
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


# ============= EvalResult =============
class EvalResultOut(BaseModel):
    """单条评测结果返回结构。

    所有 JSON 类型字段（如 target_citations）都以"JSON 字符串"形式返回，
    前端拿到后用 JSON.parse / json.loads 解析。
    这样设计是因为 SQLite 不支持原生 JSON 列。
    """

    id: int
    run_id: int
    case_id: str
    question: str
    target_answer: Optional[str] = ""
    target_citations: Optional[str] = "[]"
    target_contexts: Optional[str] = "[]"
    target_intent: Optional[str] = ""
    target_tool_name: Optional[str] = ""
    target_tool_args: Optional[str] = "{}"
    target_tool_result: Optional[str] = "{}"
    target_confidence: Optional[str] = ""
    refused: bool
    latency_ms: float
    success: bool
    error_message: Optional[str] = ""
    scores_json: Optional[str] = "{}"
    overall_score: float
    passed: bool
    error_type: Optional[str] = ""
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============= Report =============
class ReportSummaryOut(BaseModel):
    """报告摘要返回结构。"""

    run_id: int
    summary: Dict[str, Any]
    report_path_json: Optional[str] = ""
    report_path_excel: Optional[str] = ""


# ============= 回归对比 =============
class RegressionCompareOut(BaseModel):
    """版本对比返回结构。"""

    baseline_run_id: int
    current_run_id: int
    baseline_score: float
    current_score: float
    delta: float                                    # current - baseline
    improved_cases: List[Dict[str, Any]]            # 由错变对
    regressed_cases: List[Dict[str, Any]]           # 由对变错
    unchanged_cases_count: int
    metric_deltas: Dict[str, float]                 # 各 evaluator 平均分变化
    error_type_changes: Dict[str, Dict[str, int]]   # 各 error_type 数量变化
    conclusion: str                                 # 文字结论


# ============= Target System =============
class TargetSystemPingRequest(BaseModel):
    """检查被测系统连通性的请求。"""

    base_url: str


class TargetSystemPingResponse(BaseModel):
    """检查被测系统连通性的响应。"""

    base_url: str
    reachable: bool
    detail: str
