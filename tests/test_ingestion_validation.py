"""Tests for src/components/data_ingestion.py (load_raw_data) and data_validation.py."""

import pytest

from src.components.data_ingestion import load_raw_data
from src.components.data_validation import DataValidation
from src.config.config import RAW_FILES
from src.entity.config_entity import DataValidationConfig
from src.exception import CustomException


def test_load_raw_data_reads_every_table(raw_dir):
    tables = load_raw_data(raw_dir)
    assert set(tables) == set(RAW_FILES)
    assert len(tables["orders"]) == 8


def test_load_raw_data_missing_file_raises_custom_exception(tmp_path):
    with pytest.raises(CustomException) as err:
        load_raw_data(tmp_path)
    assert "Raw file not found" in str(err.value)


def test_validation_passes_on_clean_data(raw_tables, tmp_path):
    validator = DataValidation(DataValidationConfig(report_path=tmp_path / "report.json"))
    report = validator.validate(raw_tables)
    assert report["passed"]
    assert report["unique_customers"] == 5
    assert report["customer_ids"] == 8          # the customer_id vs customer_unique_id trap
    assert (tmp_path / "report.json").exists()


def test_validation_flags_duplicate_keys(raw_tables, tmp_path):
    raw_tables["payments"] = raw_tables["payments"].iloc[[0, 0, 1]]
    validator = DataValidation(DataValidationConfig(report_path=tmp_path / "r.json"))
    report = validator.validate(raw_tables)
    assert report["duplicate_keys"]["payments"] == 1
    assert not report["passed"]


def test_validation_stops_on_missing_column(raw_tables, tmp_path):
    raw_tables["orders"] = raw_tables["orders"].drop(columns="order_status")
    validator = DataValidation(DataValidationConfig(report_path=tmp_path / "r.json"))
    with pytest.raises(CustomException):
        validator.validate(raw_tables)
