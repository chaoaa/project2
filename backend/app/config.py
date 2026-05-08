"""全局配置模块。

【作用】
读取项目根目录的 .env 文件，把所有可调参数集中管理。
其他模块都通过 `from app.config import settings` 拿配置。

【为什么用 pydantic-settings 而不是直接 os.environ.get】
1. 自动类型转换："true" → True, "60" → int(60)。
2. 自动校验，配错时启动直接报错，而不是运行时才崩。
3. IDE 类型提示更友好。

【小白扩展点】
- 想加新配置：在 Settings 类里新增字段 + 在 .env.example 里加默认值。
- 想改评测权重：直接改下方 EVAL_WEIGHTS 字典，无需改业务代码。
"""
from __future__ import annotations  # 让类型注解全部按字符串解析，兼容 3.8+

import os
from functools import lru_cache  # 用于实现"全局单例"
from pathlib import Path
from typing import Dict

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ============================================================
# 路径常量
# ============================================================
# __file__ 指向当前 config.py 文件的绝对路径
# .resolve() = 转成绝对路径并解析符号链接
# .parent.parent = backend/app -> backend
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent              # 项目根目录
STORAGE_DIR = BACKEND_DIR / "app" / "storage"  # 运行时数据目录
DATASETS_DIR = STORAGE_DIR / "datasets"        # 上传的数据集存放处
REPORTS_DIR = STORAGE_DIR / "reports"          # 评测报告存放处

# 启动时确保目录存在；exist_ok=True 表示已存在不报错
for _d in (STORAGE_DIR, DATASETS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 主配置类（单例模式）
# ============================================================
class Settings(BaseSettings):
    """从 .env 加载的全局配置。

    每个字段：
    - default：默认值（.env 没配时使用）
    - alias：.env 中的字段名（大小写不敏感，但通常写大写）
    """

    # ---- 数据库 ----
    # SQLite 适合本地 demo；改成 postgresql:// 即可切到 Postgres
    database_url: str = Field(
        default="sqlite:///./app/storage/eval_platform.db",
        alias="DATABASE_URL",
    )

    # ---- Judge LLM (LLM-as-a-Judge) ----
    # base_url 是 OpenAI 兼容服务的入口（DeepSeek / Moonshot / OpenAI 都支持）
    judge_llm_base_url: str = Field(default="https://api.deepseek.com", alias="JUDGE_LLM_BASE_URL")
    # API Key 不写死、不入库；通过 .env 注入
    judge_llm_api_key: str = Field(default="", alias="JUDGE_LLM_API_KEY")
    judge_llm_model: str = Field(default="deepseek-chat", alias="JUDGE_LLM_MODEL")
    # 总开关；即使为 True，没有 API Key 时仍会自动跳过
    enable_judge_llm: bool = Field(default=False, alias="ENABLE_JUDGE_LLM")
    judge_llm_timeout_seconds: int = Field(default=60, alias="JUDGE_LLM_TIMEOUT_SECONDS")

    # ---- Embedding（语义相似度模型） ----
    # 中文小模型，约 100MB；首次使用会自动从 HuggingFace 下载
    embedding_model: str = Field(default="BAAI/bge-small-zh-v1.5", alias="EMBEDDING_MODEL")

    # ---- 默认被测系统 ----
    # 项目 1 的 RAG/Agent 服务地址；前端可在请求里覆盖
    default_target_base_url: str = Field(
        default="http://localhost:8000", alias="DEFAULT_TARGET_BASE_URL"
    )

    # ---- HTTP 调用参数 ----
    request_timeout_seconds: int = Field(default=60, alias="REQUEST_TIMEOUT_SECONDS")
    # 最大重试次数（首次失败后再试的次数；总尝试 = 1 + max_retry_times）
    max_retry_times: int = Field(default=2, alias="MAX_RETRY_TIMES")

    # ---- 评分阈值 ----
    # 分数 < low_score_threshold 视为"低分样本"，写进 Bad Cases
    low_score_threshold: float = Field(default=0.6, alias="LOW_SCORE_THRESHOLD")
    # 分数 >= pass_score_threshold 视为"通过"
    pass_score_threshold: float = Field(default=0.7, alias="PASS_SCORE_THRESHOLD")

    # ---- 端口（仅用于文档/前端默认值） ----
    eval_platform_port: int = Field(default=8100, alias="EVAL_PLATFORM_PORT")

    # SettingsConfigDict 是 pydantic-settings 的配置块
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),  # 从 backend/.env 读取
        env_file_encoding="utf-8",
        case_sensitive=False,                # 大小写不敏感
        extra="ignore",                      # .env 里有多余字段不报错
    )

    # ---- 派生属性 ----
    @property
    def judge_llm_enabled_effective(self) -> bool:
        """Judge LLM 实际是否可用：开关打开 + API Key 非空。

        @property 装饰器把方法变成"只读属性"，调用方写：settings.judge_llm_enabled_effective
        而不是 settings.judge_llm_enabled_effective()。
        """
        return bool(self.enable_judge_llm and self.judge_llm_api_key.strip())


# ============================================================
# 评测权重配置（核心）
# ============================================================
# 不同模式下 evaluator 的加权方式。
# 调整这里的数值就能改变各类评测的"侧重点"，而不需要动业务代码。
#
# 例：rag 模式总分 = retrieval*0.25 + generation*0.35 + citation*0.25 + rule*0.15
#
# 权重之和不严格要求等于 1.0；compute_overall_score 会按 sum 归一化。
EVAL_WEIGHTS: Dict[str, Dict[str, float]] = {
    # 普通 RAG 问答：检索准 + 答案对 + 引用对，三者并重
    "rag": {
        "retrieval": 0.25,
        "generation": 0.35,
        "citation": 0.25,
        "rule": 0.15,
    },
    # Agent：工具调用是关键，所以 agent 权重最高；额外考核延迟
    "agent": {
        "agent": 0.35,
        "generation": 0.25,
        "citation": 0.20,
        "rule": 0.10,
        "latency": 0.10,
    },
    # 拒答类：拒答正确性最重要（rule 主导），辅以 Judge 判定拒答措辞
    "refusal": {
        "rule": 0.40,
        "generation": 0.20,
        "citation": 0.10,
        "judge": 0.30,
    },
    # 仅检索：检索本身就是核心，rule 用来检查是否返回了非空 chunks
    "retrieve": {
        "retrieval": 0.70,
        "rule": 0.30,
    },
}


# ============================================================
# 错误归因优先级
# ============================================================
# 同一条样本可能同时命中多种错误类型，按这里的顺序优先归类。
# 例：调用超时同时也"答案为空"，应优先归为 timeout_error 而非 format_error。
ERROR_TYPE_PRIORITY = [
    "target_system_error",  # 被测系统接口直接挂了
    "timeout_error",        # 超时
    "format_error",         # 答案为空 / 字段缺失
    "refusal_error",        # 该拒答没拒答 / 不该拒答却拒答
    "tool_error",           # Agent 工具调用错误
    "retrieval_miss",       # 检索没命中
    "citation_error",       # 引用错误
    "hallucination",        # 幻觉
    "wrong_answer",         # 答案错（兜底分类）
    "unknown_error",        # 兜底
]


# ============================================================
# 全局单例
# ============================================================
@lru_cache  # 缓存装饰器：第一次调用真的实例化，后续都返回缓存
def get_settings() -> Settings:
    """返回全局唯一的 Settings 实例（单例模式）。

    使用 lru_cache 是 Python 实现单例的最简方式。
    """
    return Settings()


# 直接导出实例，让其它模块写：from app.config import settings
settings = get_settings()


# ---- 路径访问的辅助函数（供 services 使用）----
def get_storage_dir() -> Path:
    return STORAGE_DIR


def get_datasets_dir() -> Path:
    return DATASETS_DIR


def get_reports_dir() -> Path:
    return REPORTS_DIR
