"""时间相关工具。"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def stopwatch() -> Iterator[dict]:
    """计时上下文管理器（精确到毫秒）。

    用法：
        with stopwatch() as sw:
            do_work()
        print(sw["elapsed_ms"])

    实现原理：
    - time.perf_counter() 是 Python 中最高精度的计时方法（不受系统时间调整影响）
    - @contextmanager 把生成器函数变成支持 with 语法的上下文管理器
    - yield 之前 = 进入 with 时执行；yield 之后 = 离开 with 时执行（无论是否异常）
    """
    state = {"start": time.perf_counter(), "elapsed_ms": 0.0}
    try:
        yield state
    finally:
        # 即使 with 块里抛异常，也会更新 elapsed_ms
        state["elapsed_ms"] = (time.perf_counter() - state["start"]) * 1000.0


def now_ms() -> float:
    """当前 Unix 时间戳（毫秒）。"""
    return time.time() * 1000.0
