"""FastAPI 应用入口。

【FastAPI 是什么】
现代 Python Web 框架，特点：
- 基于类型注解自动生成 OpenAPI 文档（/docs 页面）
- 异步性能强（基于 Starlette + uvicorn）
- 与 Pydantic 深度集成

【启动方式】
  cd backend
  uvicorn app.main:app --reload --port 8100

  解释：
  - uvicorn = ASGI 服务器
  - app.main = 模块路径（backend/app/main.py）
  - :app = 模块里名为 app 的 FastAPI 实例
  - --reload = 代码改动自动重启（开发模式）
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import datasets, eval_runs, health, reports, target_systems
from app.config import settings
from app.database import init_db
from app.utils.logger import logger


def create_app() -> FastAPI:
    """工厂函数：创建并配置 FastAPI 应用。

    使用工厂模式（而不是直接 app = FastAPI()）的好处：
    - 测试时可以创建多个独立 app 实例
    - 配置逻辑集中，便于修改
    """
    app = FastAPI(
        title="RAG/Agent 自动化评测平台",
        version=__version__,
        description=(
            "面向高校政策问答 RAG / Agent 系统的自动化评测平台。\n\n"
            "支持数据集管理、批量评测、规则 + 语义 + LLM-as-a-Judge 混合评分、"
            "错误归因、版本回归对比、报告导出。"
        ),
    )

    # ---- CORS：允许跨域 ----
    # Streamlit 和后端不在同一端口，必须开 CORS 才能让前端 JS 调用
    # 生产环境应限制 allow_origins 到具体域名
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],     # 允许任何来源（demo 用）
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- 启动钩子：建表 + 打印初始信息 ----
    @app.on_event("startup")
    def _startup() -> None:
        # 第一次启动时自动建表（已存在不会覆盖）
        init_db()
        logger.info("====== RAG/Agent 评测平台启动 ======")
        logger.info(f"DB: {settings.database_url}")
        logger.info(f"默认被测系统: {settings.default_target_base_url}")
        logger.info(
            f"Judge LLM: {'启用' if settings.judge_llm_enabled_effective else '未启用'} "
            f"(model={settings.judge_llm_model})"
        )

    # ---- 注册路由 ----
    # 每个 router 对应一组接口，前缀已在各模块里定义
    app.include_router(health.router)
    app.include_router(datasets.router)
    app.include_router(eval_runs.router)
    app.include_router(reports.router)
    app.include_router(target_systems.router)

    @app.get("/")
    def index() -> dict:
        """根路径：方便快速验证服务起来了。"""
        return {
            "service": "rag-agent-eval-platform",
            "version": __version__,
            "docs": "/docs",
        }

    return app


# 模块级变量；uvicorn 通过 "app.main:app" 找到这个对象
app = create_app()
