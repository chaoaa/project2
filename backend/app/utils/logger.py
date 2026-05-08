"""统一日志模块：基于 loguru。

【为什么用 loguru 而不是标准库 logging】
1. 一行配置就有彩色、时间戳、文件位置、调用栈
2. loguru.logger 是全局单例，到处 from app.utils.logger import logger 即可
3. 异常打印更友好（自动展示 traceback）

【用法】
    from app.utils.logger import logger
    logger.info("hello")
    logger.warning("...")
    logger.exception("出错了")  # 自动带 traceback
"""
from __future__ import annotations

import sys

# 这里给 loguru 的 logger 起了别名 _logger，避免和我们后面导出的 logger 重名混淆
from loguru import logger as _logger


def _setup() -> None:
    """配置 loguru：移除默认 handler，自定义格式。"""
    # 移除 loguru 默认输出（避免重复打印）
    _logger.remove()
    _logger.add(
        sys.stdout,                          # 输出到标准输出
        level="INFO",                        # 最低级别 INFO；DEBUG 不打印
        format=(                             # 自定义格式（带颜色）
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <7}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
    )


# 模块导入时立即配置一次
_setup()
# 对外暴露：业务代码 from app.utils.logger import logger
logger = _logger
