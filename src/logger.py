"""
E-commerce CLV — Logging (Unit 2)
=================================
Every run writes a new timestamped log file into <project root>/logs/.
The folder is anchored to the project root, so running from notebooks/
or tests/ does not create stray logs/ folders.
"""

import logging
from datetime import datetime

from src.config.config import LOG_DIR

LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"
LOG_FILE_PATH = LOG_DIR / LOG_FILE

logging.basicConfig(
    filename=LOG_FILE_PATH,
    format="[%(asctime)s] line %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
