"""
E-commerce CLV — Helper Functions
=================================
Saving / loading of pickled objects (preprocessor, model) and JSON reports.
"""

import json
import pickle
import sys
from pathlib import Path

from src.exception import CustomException
from src.logger import logging


def save_object(obj, file_path) -> None:
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(obj, f)
        logging.info(f"Saved object to {file_path}")
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    try:
        with open(file_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise CustomException(e, sys)


def save_json(data: dict, file_path) -> None:
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logging.info(f"Saved report to {file_path}")
    except Exception as e:
        raise CustomException(e, sys)
