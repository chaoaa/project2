"""被测系统客户端：抽象项目1的 RAG / Agent / Retrieve 接口调用。

【为什么要做这个抽象】
评测平台不能写死项目1的接口细节，否则将来切换被测系统就得改代码。
TargetSystemClient 把"调用一个 RAG/Agent 系统"封装成统一接口：
    client.call_by_mode("agent", "我能申请奖学金吗？")  →  TargetOutput

【设计要点】
1. 单条样本失败不影响整体评测：每次 _call() 都 catch 全部异常
2. 自动重试：tenacity 在网络抖动时重试
3. 字段归一化：项目1的字段名可能与我们假设不同，_fill_target_output 做兼容
4. 记录 latency_ms：从发起请求到收到响应的实际耗时（不含网络以外的 overhead）
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import httpx
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_fixed,
)

from app.config import settings
from app.evaluators.base import TargetOutput
from app.utils.logger import logger


class TargetSystemClient:
    """对应项目 1 的三个接口：

    - POST /api/chat/query    （RAG 问答）
    - POST /api/chat/agent    （Agent 问答）
    - POST /api/chat/retrieve （仅检索）
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        # rstrip("/") 去掉末尾斜杠，避免拼出 //api 这种异常 URL
        self.base_url = (base_url or settings.default_target_base_url).rstrip("/")
        self.timeout = timeout_seconds or settings.request_timeout_seconds
        # max_retries=None 时使用默认值；显式传 0 则一次都不重试
        self.max_retries = max_retries if max_retries is not None else settings.max_retry_times

    # =====================================================================
    # 内部 HTTP 调用（带重试）
    # =====================================================================
    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST 请求 + tenacity 自动重试。"""
        url = f"{self.base_url}{path}"

        # tenacity 装饰器：
        # - stop_after_attempt(N)：最多尝试 N 次（包含首次）
        # - wait_fixed(1)：每次失败等 1 秒
        # - retry_if_exception_type(...)：仅特定异常重试，不要把"业务错误"也重试
        # - reraise=True：重试耗尽后重新抛出原异常
        @retry(
            stop=stop_after_attempt(max(1, self.max_retries + 1)),
            wait=wait_fixed(1),
            retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
            reraise=True,
        )
        def _do() -> Dict[str, Any]:
            # 每次重试新建 client，避免连接池污染
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()  # 4xx/5xx 抛 HTTPStatusError
                return resp.json()

        return _do()

    # =====================================================================
    # 公共接口
    # =====================================================================
    def health(self) -> bool:
        """快速健康检查（用于"检查被测系统连通性"按钮）。"""
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/api/health")
                return resp.status_code < 500
        except Exception:  # noqa: BLE001
            return False

    def call_rag(self, question: str) -> TargetOutput:
        """调用 /api/chat/query（RAG 模式）。"""
        return self._call(
            path="/api/chat/query",
            payload={"question": question, "mode": "rag"},
            mode="rag",
        )

    def call_agent(self, question: str) -> TargetOutput:
        """调用 /api/chat/agent（Agent 模式）。"""
        return self._call(
            path="/api/chat/agent",
            payload={"question": question},
            mode="agent",
        )

    def call_retrieve(self, question: str, top_k: int = 6) -> TargetOutput:
        """调用 /api/chat/retrieve（仅检索）。"""
        return self._call(
            path="/api/chat/retrieve",
            payload={"question": question, "top_k": top_k},
            mode="retrieve",
        )

    def call_by_mode(self, mode: str, question: str) -> TargetOutput:
        """根据 mode 派发到对应接口。"""
        m = (mode or "rag").lower()
        if m == "agent":
            return self.call_agent(question)
        if m == "retrieve":
            return self.call_retrieve(question)
        return self.call_rag(question)

    # =====================================================================
    # 通用调用 + 字段归一化
    # =====================================================================
    def _call(self, path: str, payload: Dict[str, Any], mode: str) -> TargetOutput:
        """所有接口最终都走这里：发请求 + 计时 + 异常分类。"""
        # 高精度计时（不受系统时间调整影响）
        start = time.perf_counter()
        out = TargetOutput()
        try:
            data = self._post(path, payload)
            # 即使 LLM 返回异常字段，至少把 raw 保留方便调试
            out.raw_response = data if isinstance(data, dict) else {"data": data}
            self._fill_target_output(out, data, mode)
            out.success = True

        except RetryError as e:  # noqa: F841
            # 重试耗尽
            out.success = False
            out.error_message = f"请求重试失败：{e.last_attempt.exception()}"
            logger.warning(f"[TargetClient] retry exhausted: {out.error_message}")

        except httpx.HTTPStatusError as e:
            # 4xx / 5xx
            out.success = False
            out.error_message = f"HTTP {e.response.status_code}: {e.response.text[:300]}"
            logger.warning(f"[TargetClient] HTTP error: {out.error_message}")

        except httpx.TimeoutException as e:  # noqa: F841
            out.success = False
            out.error_message = f"请求超时（>{self.timeout}s）"
            logger.warning(f"[TargetClient] timeout calling {path}")

        except Exception as e:  # noqa: BLE001
            # 兜底：包括连接失败、JSON 解析失败等
            out.success = False
            out.error_message = f"调用异常：{type(e).__name__}: {e}"
            logger.warning(f"[TargetClient] unexpected error: {out.error_message}")

        finally:
            # 无论成功失败都记录 latency
            out.latency_ms = (time.perf_counter() - start) * 1000.0
        return out

    @staticmethod
    def _fill_target_output(out: TargetOutput, data: Dict[str, Any], mode: str) -> None:
        """把项目1的响应字段映射到 TargetOutput。

        【兼容多种字段名】
        项目1可能使用不同命名，这里做归一化：
        - tool_args / tool_arguments 都接受
        - tool_result 是字典或字符串都接受
        - chunks（仅检索接口） / contexts 都接受
        """
        if not isinstance(data, dict):
            return
        out.answer = str(data.get("answer", "") or "")
        out.intent = str(data.get("intent", "") or "")
        out.tool_name = str(data.get("tool_name", "") or "")
        out.confidence = str(data.get("confidence", "") or "")
        out.refused = bool(data.get("refused", False))

        # ---- tool_args 兼容 ----
        tool_args = data.get("tool_args") or data.get("tool_arguments") or {}
        if isinstance(tool_args, dict):
            out.tool_args = tool_args

        # ---- tool_result 兼容（字符串包装成 dict）----
        tool_result = data.get("tool_result") or {}
        if isinstance(tool_result, dict):
            out.tool_result = tool_result
        elif tool_result:
            # 把非 dict 结果包成 {"result": ...} 形式，方便后续统一处理
            out.tool_result = {"result": tool_result}

        # ---- citations ----
        citations = data.get("citations") or []
        if isinstance(citations, list):
            # 字符串元素包成 {"text": str}
            out.citations = [c if isinstance(c, dict) else {"text": str(c)} for c in citations]

        # ---- contexts / chunks ----
        contexts = data.get("contexts") or data.get("chunks") or []
        if isinstance(contexts, list):
            out.contexts = [c if isinstance(c, dict) else {"text": str(c)} for c in contexts]

        # 检索模式特殊处理：chunks 优先
        if mode == "retrieve" and not out.contexts:
            chunks = data.get("chunks") or []
            if isinstance(chunks, list):
                out.contexts = [c if isinstance(c, dict) else {"text": str(c)} for c in chunks]
