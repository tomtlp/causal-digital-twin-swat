"""日志初始化工具。"""

import logging


def get_logger(name: str) -> logging.Logger:
    """返回项目统一格式的 logger。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger(name)
