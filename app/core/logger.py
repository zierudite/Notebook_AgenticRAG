"""
统一日志模块：基于 loguru 实现。
"""

import sys
import logging
from loguru import logger as _loguru_logger


class _InterceptHandler(logging.Handler):
    """将标准库 logging 日志拦截并转发给 loguru"""
    def emit(self, record):
        try:
            level = _loguru_logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1
        _loguru_logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def setup_logger(level: str = "INFO"):
    """配置 loguru 全局日志"""
    _loguru_logger.remove()
    _loguru_logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True,
    )
    _loguru_logger.add(
        "logs/app_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="00:00",
        retention="7 days",
        encoding="utf-8",
    )

    logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)


def get_logger(name: str):
    """获取与标准 logging 兼容的 logger（日志会转发到 loguru）"""
    return logging.getLogger(name)


setup_logger()
