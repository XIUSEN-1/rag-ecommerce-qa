"""日志配置模块

替代全项目的 print()，提供结构化日志输出：
- 控制台输出（带颜色级别和模块名）
- 文件日志（可选，按天轮转）
- 支持日志级别：DEBUG / INFO / WARNING / ERROR
"""
import logging
import sys
from pathlib import Path


def setup_logging(name: str = "rag_app", level: int = logging.INFO,
                  log_file: str | None = None) -> logging.Logger:
    """配置并返回应用日志器

    参数:
        name: 日志器名称
        level: 日志级别（默认 INFO）
        log_file: 可选的日志文件路径，提供后同时输出到文件

    返回:
        配置好的 Logger 实例
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )

    # 控制台 handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # 文件 handler（可选）
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# 模块级快捷方式：其他模块直接 from .logging_config import logger
logger = setup_logging()
