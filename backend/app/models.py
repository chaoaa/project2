"""SQLAlchemy ORM 模型定义。

【这个文件做什么】
定义数据库的"表"——每一个 Python 类对应一张表，每一个属性对应一个字段。

【核心实体】
- Dataset：评测数据集（一份 CSV 解析后存到这里）
- EvalCase：单条评测样本（一份数据集包含多个 case）
- EvalRun：一次完整评测运行（针对某个数据集 + 某个被测系统版本）
- EvalResult：单条样本的评测结果（含 trace + 评分）
- Report：评测报告（指向 JSON / Excel 文件路径）

【Trace 信息】
Trace（被测系统执行轨迹）直接内联存储在 EvalResult 的字段里，
比如 target_citations、target_contexts、target_tool_result。
不另立 traces 表是为了减少表关联，简化查询。

【关键 Python 语法】
- Mapped[X]：SQLAlchemy 2.x 类型注解，告诉 ORM "这是一列，类型为 X"
- mapped_column(...)：列定义函数，等价于旧版的 Column(...)
- ForeignKey：外键，关联到另一张表
- relationship：声明 ORM 层关系（不是 SQL 外键），用于 .cases / .runs 这种属性访问
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class Dataset(Base):
    """评测数据集表。一份 CSV/JSON 文件解析后存为一行。"""

    __tablename__ = "datasets"

    # primary_key=True：主键；autoincrement=True：自增 ID
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # unique=True：name 不允许重复（重名时 dataset_service 会自动加后缀）
    name: Mapped[str] = mapped_column(String(256), nullable=False, unique=True)
    # Optional[str] + default="" 表示可空字符串字段
    description: Mapped[Optional[str]] = mapped_column(Text, default="")
    # 上传文件保存的物理路径，方便后续重新解析或下载
    file_path: Mapped[Optional[str]] = mapped_column(String(512), default="")
    # 样本数（冗余字段，便于列表页快速展示）
    case_count: Mapped[int] = mapped_column(Integer, default=0)
    # 创建时间，default=datetime.utcnow 让 ORM 自动填充
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # ---- ORM 关系（不是 SQL 外键，仅供 Python 层访问）----
    # back_populates 让两边互相引用（在 EvalCase 里也声明了 dataset 字段）
    # cascade="all, delete-orphan"：删除 dataset 时，所有 cases 一起删
    cases: Mapped[list["EvalCase"]] = relationship(
        "EvalCase", back_populates="dataset", cascade="all, delete-orphan"
    )
    runs: Mapped[list["EvalRun"]] = relationship("EvalRun", back_populates="dataset")


class EvalCase(Base):
    """单条评测样本（一行 CSV 对应一个 EvalCase）。

    所有 expected_* 字段都是"标注信息"，用来对比模型实际输出。
    """

    __tablename__ = "eval_cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 外键关联 datasets 表；ondelete="CASCADE" 让数据库层也级联删除
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))

    # 业务 ID（CSV 里的 case_id 列），方便人类识别，例如 "SC-001"
    case_id: Mapped[str] = mapped_column(String(128), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)

    # 样本类型：fact_qa / condition_check / refusal / tool_calling 等
    case_type: Mapped[str] = mapped_column(String(64), default="fact_qa")
    # 难度：easy / medium / hard
    difficulty: Mapped[str] = mapped_column(String(16), default="medium")
    # 评测模式：rag / agent / retrieve（决定调用哪个接口）
    mode: Mapped[str] = mapped_column(String(16), default="rag")

    # ---- 标注信息（用来评分） ----
    expected_answer: Mapped[Optional[str]] = mapped_column(Text, default="")
    # 期望关键词，CSV 里用 ; 分隔，例如 "GPA;3.0;不及格"
    expected_keywords: Mapped[Optional[str]] = mapped_column(Text, default="")
    # 期望引用的源文件名
    expected_source: Mapped[Optional[str]] = mapped_column(String(512), default="")
    # 人工标注的"应该被检索到的依据原文"，用于检索语义相似度评分
    golden_context: Mapped[Optional[str]] = mapped_column(Text, default="")

    # ---- Agent 相关 ----
    expected_tool: Mapped[Optional[str]] = mapped_column(String(128), default="")
    # 期望工具参数；存为 JSON 字符串（SQLite 不原生支持 JSON 列）
    expected_tool_args: Mapped[Optional[str]] = mapped_column(Text, default="")

    # 是否应当拒答（用于评测拒答能力）
    must_refuse: Mapped[bool] = mapped_column(Boolean, default=False)
    # 该样本特有的评分标准；为空时使用 case_type 默认 rubric
    rubric: Mapped[Optional[str]] = mapped_column(Text, default="")
    # 标签，用 ; 分隔，例如 "奖学金;条件判断"
    tags: Mapped[Optional[str]] = mapped_column(Text, default="")

    dataset: Mapped[Dataset] = relationship("Dataset", back_populates="cases")


class EvalRun(Base):
    """一次完整的评测运行。

    一次 run = 选定一个 dataset + 选定一个被测系统 + 跑一遍。
    同一份 dataset 可以发起多次 run（用于版本对比）。
    """

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))

    # 被测系统配置（用于版本对比时区分）
    target_base_url: Mapped[str] = mapped_column(String(512), default="")
    target_version: Mapped[str] = mapped_column(String(128), default="")
    # 创建时的额外配置（mode、enable_judge 等），存 JSON 字符串
    run_config: Mapped[Optional[str]] = mapped_column(Text, default="{}")

    # 状态机：pending → running → finished / failed
    status: Mapped[str] = mapped_column(String(32), default="pending")
    # 进度信息（前端显示进度条用）
    total_cases: Mapped[int] = mapped_column(Integer, default=0)
    completed_cases: Mapped[int] = mapped_column(Integer, default=0)
    overall_score: Mapped[float] = mapped_column(Float, default=0.0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, default="")

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    # 这两个时间字段为可空：started_at 在开始时填，finished_at 在结束时填
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    dataset: Mapped[Dataset] = relationship("Dataset", back_populates="runs")
    # 一个 run 包含多条 result（一个样本一条）
    results: Mapped[list["EvalResult"]] = relationship(
        "EvalResult", back_populates="run", cascade="all, delete-orphan"
    )
    reports: Mapped[list["Report"]] = relationship(
        "Report", back_populates="run", cascade="all, delete-orphan"
    )


class EvalResult(Base):
    """单条样本的评测结果。

    每个 EvalRun × EvalCase 产生一条 EvalResult。
    包含两大块信息：
    1. 被测系统返回的 trace（target_* 字段）
    2. 评分结果（scores_json、overall_score、error_type 等）
    """

    __tablename__ = "eval_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("eval_runs.id", ondelete="CASCADE"))
    # 这里冗余存 case_id（业务 ID）和 question，方便不 join 也能展示
    case_id: Mapped[str] = mapped_column(String(128))
    question: Mapped[str] = mapped_column(Text)

    # ---- 被测系统响应（Trace） ----
    target_answer: Mapped[Optional[str]] = mapped_column(Text, default="")
    # citations / contexts / tool_args / tool_result 都存 JSON 字符串
    target_citations: Mapped[Optional[str]] = mapped_column(Text, default="[]")
    target_contexts: Mapped[Optional[str]] = mapped_column(Text, default="[]")
    target_intent: Mapped[Optional[str]] = mapped_column(String(128), default="")
    target_tool_name: Mapped[Optional[str]] = mapped_column(String(128), default="")
    target_tool_args: Mapped[Optional[str]] = mapped_column(Text, default="{}")
    target_tool_result: Mapped[Optional[str]] = mapped_column(Text, default="{}")
    target_confidence: Mapped[Optional[str]] = mapped_column(String(32), default="")
    refused: Mapped[bool] = mapped_column(Boolean, default=False)

    # ---- 工程指标 ----
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    success: Mapped[bool] = mapped_column(Boolean, default=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, default="")

    # ---- 评分结果 ----
    # scores_json 存所有 evaluator 的输出（包括各项详情），方便前端深入展示
    scores_json: Mapped[Optional[str]] = mapped_column(Text, default="{}")
    overall_score: Mapped[float] = mapped_column(Float, default=0.0)
    passed: Mapped[bool] = mapped_column(Boolean, default=False)
    # 错误归因结果，例如 "retrieval_miss" / "hallucination"
    error_type: Mapped[Optional[str]] = mapped_column(String(64), default="")

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    run: Mapped[EvalRun] = relationship("EvalRun", back_populates="results")


class Report(Base):
    """评测报告记录。

    实际报告文件保存在磁盘（reports/run_X_xxxx.json / .xlsx），
    这张表只存"指针"和精简摘要。
    """

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("eval_runs.id", ondelete="CASCADE"))
    report_path_json: Mapped[Optional[str]] = mapped_column(String(512), default="")
    report_path_excel: Mapped[Optional[str]] = mapped_column(String(512), default="")
    # 精简摘要（不含 rows，避免膨胀）
    summary_json: Mapped[Optional[str]] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    run: Mapped[EvalRun] = relationship("EvalRun", back_populates="reports")
