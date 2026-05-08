"""健康检查接口。

【作用】
- 给监控系统 / 容器编排（k8s）的 liveness probe 用
- 前端"检查后端连通性"按钮用
- 顺便暴露 Judge LLM 的配置状态（前端可据此提示用户）
"""
from __future__ import annotations

from fastapi import APIRouter

from app import __version__
from app.config import settings
from app.schemas import HealthResponse

# APIRouter 是 FastAPI 的"子路由"，prefix 让本模块所有接口统一加 /api/health 前缀
# tags 在 /docs 文档页用于分组展示
router = APIRouter(prefix="/api/health", tags=["health"])


@router.get("", response_model=HealthResponse)
def health() -> HealthResponse:
    """GET /api/health → 返回服务状态。

    response_model=HealthResponse：FastAPI 用这个 Schema 验证返回值并生成 OpenAPI 文档。
    """
    return HealthResponse(
        status="ok",
        service="rag-agent-eval-platform",
        version=__version__,
        # 区分"开关"和"实际可用"两个状态：
        # judge_llm_enabled：.env 里 ENABLE_JUDGE_LLM 的值
        # judge_llm_configured：API Key 是否非空
        # 两者都为 True 才能真正调用
        judge_llm_enabled=settings.enable_judge_llm,
        judge_llm_configured=bool(settings.judge_llm_api_key.strip()),
    )
