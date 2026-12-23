import logging
import os
from datetime import datetime
from typing import Optional

from base.config import Config

LOG_ROOT = Config.LOG_DIR
os.makedirs(LOG_ROOT, exist_ok=True)

LOG_FORMAT = (
    "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d:%(funcName)s - %(message)s"
)
DEFAULT_LOG_FORMAT = logging.Formatter(fmt=LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")


def get_logger(
    name: str = "Game RAG",
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    log_file: Optional[str] = None,
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    # 避免重复添加 Handler
    if logger.handlers:
        return logger

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)
    logger.addHandler(console_handler)

    if not log_file:
        log_file = os.path.join(
            LOG_ROOT,
            f"gamerag_{datetime.now().strftime('%Y%m%d')}.log",
        )
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)
    logger.addHandler(file_handler)
    return logger


logger = get_logger(
    name="Game RAG",
    console_level=Config.LOG_CONSOLE_LEVEL,
    file_level=Config.LOG_FILE_LEVEL,
)

if __name__ == "__main__":
    logger.info("logger ready")
