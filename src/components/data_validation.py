"""
E-commerce CLV — Data Validation
================================
Checks the raw Olist tables BEFORE any feature is built:
  - Required columns present (missing columns stop the pipeline)
  - Row counts
  - Missing values per table
  - Duplicate primary keys (would double-count revenue)
  - Order timestamps that cannot be parsed, and the date range
  - Negative prices / payments, zero-value payments
  - Orders with no payment record or no items
  - Order status distribution

Everything except missing columns is recorded, not fatal. The report
is saved as JSON to reports/metrics/data_validation_report.json.
"""

import sys

import pandas as pd

from src.config.config import PRIMARY_KEYS, REQUIRED_COLUMNS, TIMESTAMP_COL
from src.entity.config_entity import DataValidationConfig
from src.exception import CustomException
from src.logger import logging
from src.utils import save_json


class DataValidation:
    def __init__(self, config: DataValidationConfig = DataValidationConfig()):
        self.config = config

    @staticmethod
    def check_schema(tables: dict) -> dict:
        missing = {}
        for name, columns in REQUIRED_COLUMNS.items():
            if name not in tables:
                missing[name] = ["<table missing>"]
                continue
            absent = [c for c in columns if c not in tables[name].columns]
            if absent:
                missing[name] = absent
        return missing

    def validate(self, tables: dict, save: bool = True) -> dict:
        try:
            report = {}

            # 1. Schema (blocking)
            missing_columns = self.check_schema(tables)
            report["schema_ok"] = not missing_columns
            report["missing_columns"] = missing_columns
            if missing_columns:
                raise ValueError(f"Required columns missing: {missing_columns}")

            # 2. Row counts and missing values
            report["row_counts"] = {name: int(len(df)) for name, df in tables.items()}
            report["missing_values"] = {
                name: {c: int(n) for c, n in df.isnull().sum().items() if n > 0}
                for name, df in tables.items()
            }

            # 3. Duplicate primary keys
            report["duplicate_keys"] = {
                name: int(tables[name].duplicated(subset=keys).sum())
                for name, keys in PRIMARY_KEYS.items()
            }

            # 4. Timestamps
            orders = tables["orders"]
            ts = pd.to_datetime(orders[TIMESTAMP_COL], errors="coerce")
            report["unparseable_timestamps"] = int(ts.isnull().sum())
            report["purchase_date_min"] = str(ts.min())
            report["purchase_date_max"] = str(ts.max())

            # 5. Value sanity
            items = tables["order_items"]
            payments = tables["payments"]
            report["negative_prices"] = int((items["price"] < 0).sum())
            report["negative_freight"] = int((items["freight_value"] < 0).sum())
            report["negative_payments"] = int((payments["payment_value"] < 0).sum())
            report["zero_value_payments"] = int((payments["payment_value"] == 0).sum())

            # 6. Referential checks
            report["orders_without_payment"] = int(
                (~orders["order_id"].isin(payments["order_id"])).sum()
            )
            report["orders_without_items"] = int(
                (~orders["order_id"].isin(items["order_id"])).sum()
            )
            report["unique_customers"] = int(tables["customers"]["customer_unique_id"].nunique())
            report["customer_ids"] = int(tables["customers"]["customer_id"].nunique())

            # 7. Status distribution
            report["order_status_counts"] = orders["order_status"].value_counts().to_dict()

            report["passed"] = (
                report["schema_ok"]
                and all(v == 0 for v in report["duplicate_keys"].values())
                and report["unparseable_timestamps"] == 0
                and report["negative_prices"] == 0
                and report["negative_payments"] == 0
            )

            logging.info(
                f"Data validation finished: passed={report['passed']}, "
                f"duplicate_keys={report['duplicate_keys']}"
            )
            if save:
                save_json(report, self.config.report_path)
            return report

        except Exception as e:
            raise CustomException(e, sys)
