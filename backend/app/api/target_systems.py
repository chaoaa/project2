"""被测系统连通性接口（方便前端联调）。

【为什么需要】
评测前最常见的故障：项目1根本没启动 / 端口写错。
提供 /ping 让前端在创建 run 之前先验证连通性，体验更友好。
"""
from __future__ import annotations

from fastapi import APIRouter

from app.config import settings
from app.schemas import TargetSystemPingRequest, TargetSystemPingResponse
from app.services.target_client import TargetSystemClient

router = APIRouter(prefix="/api/target-systems", tags=["target_systems"])


@router.post("/ping", response_model=TargetSystemPingResponse)
def ping(payload: TargetSystemPingRequest) -> TargetSystemPingResponse:
    """POST /api/target-systems/ping → 检查被测系统是否可达。

    实现：调用项目1的 /api/health 接口，看能否正常返回。
    """
    base = (payload.base_url or settings.default_target_base_url).rstrip("/")
    # 用短超时（5s），ping 不能等太久
    client = TargetSystemClient(base_url=base, timeout_seconds=5)
    ok = client.health()
    return TargetSystemPingResponse(
        base_url=base,
        reachable=ok,
        # 失败时给出"人类可读"的提示
        detail="连通" if ok else "无法访问，请确认被测系统已启动且 base_url 正确",
    )


@router.get("/default")
def get_default() -> dict:
    """GET /api/target-systems/default → 返回 .env 里默认的被测系统地址。

    前端首次加载时调一下，自动填到输入框默认值。
    """
    return {"default_target_base_url": settings.default_target_base_url}
