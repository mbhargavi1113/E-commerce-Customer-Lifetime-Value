"""
E-commerce CLV — Configuration Entities
=======================================
Small dataclasses describing the inputs and outputs of each pipeline
stage. Components receive one of these instead of reading global
state, which also lets the tests point every stage at a temporary folder.
"""

from dataclasses import dataclass
from pathlib import Path

from src.config.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    METRICS_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    TEST_SIZE,
)


@dataclass
class DataIngestionConfig:
    raw_dir: Path = RAW_DATA_DIR
    raw_data_path: Path = ARTIFACTS_DIR / "raw.csv"
    train_data_path: Path = ARTIFACTS_DIR / "train.csv"
    test_data_path: Path = ARTIFACTS_DIR / "test.csv"
    test_size: float = TEST_SIZE
    random_state: int = RANDOM_STATE


@dataclass
class DataValidationConfig:
    report_path: Path = METRICS_DIR / "data_validation_report.json"


@dataclass
class DataTransformationConfig:
    preprocessor_path: Path = ARTIFACTS_DIR / "preprocessor.pkl"


@dataclass
class HistoryCLVConfig:
    model_path: Path = ARTIFACTS_DIR / "history_clv_model.pkl"
    predictions_path: Path = ARTIFACTS_DIR / "history_clv_predictions.csv"
    metrics_path: Path = METRICS_DIR / "history_clv_metrics.json"


@dataclass
class ModelTrainerConfig:
    model_path: Path = ARTIFACTS_DIR / "model.pkl"
    comparison_path: Path = METRICS_DIR / "model_comparison.csv"
    metrics_path: Path = METRICS_DIR / "final_metrics.json"
    cv_folds: int = CV_FOLDS
    random_state: int = RANDOM_STATE
