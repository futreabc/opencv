import os
import sys
import logging
from datetime import datetime
from config import LOG_DIR


class Logger:
    """日志模块：统一管理系统的运行日志"""

    def __init__(self, name="FaceRecognition", log_file=None):
        """初始化日志器
        参数:
            name: 日志器名称
            log_file: 日志文件路径 (None则自动生成)
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        if not self.logger.handlers:
            if log_file is None:
                os.makedirs(LOG_DIR, exist_ok=True)
                log_file = os.path.join(LOG_DIR, f"{name}_{datetime.now().strftime('%Y%m%d')}.log")
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            try:
                console_handler.stream.reconfigure(encoding='utf-8')
            except (AttributeError, OSError):
                pass
            formatter = logging.Formatter(
                '[%(asctime)s] [%(levelname)s] %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)

    def info(self, msg):
        self.logger.info(msg)

    def warning(self, msg):
        self.logger.warning(msg)

    def error(self, msg):
        self.logger.error(msg)

    def debug(self, msg):
        self.logger.debug(msg)