"""
E-commerce CLV — Data Ingestion
===============================
Unit 2: load_raw_data() reads the raw Olist tables with logging and
        CustomException.
Unit 4: DataIngestion runs  load -> validate -> build customer table
        and saves artifacts/raw.csv, artifacts/train.csv, artifacts/test.csv.

Run on its own:  python -m src.components.data_ingestion
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.components.data_validation import DataValidation
from src.components.feature_engineering import (
    build_customer_dataset,
    check_target,
    repeat_buyer_flag,
)
from src.config.config import RAW_DATA_DIR, RAW_FILES
from src.entity.config_entity import DataIngestionConfig
from src.exception import CustomException
from src.logger import logging


def load_raw_data(raw_dir=RAW_DATA_DIR) -> dict:
    """Read every raw Olist CSV. Returns {table_name: DataFrame}."""
    try:
        logging.info("Starting data ingestion for Olist E-Commerce dataset")
        raw_dir = Path(raw_dir)
        tables = {}
        for name, file_name in RAW_FILES.items():
            path = raw_dir / file_name
            if not path.exists():
                raise FileNotFoundError(
                    f"Raw file not found: {path}. Download the Olist dataset from "
                    f"Kaggle and place the CSV files inside data/raw/."
                )
            # utf-8-sig strips the hidden BOM in the category translation file
            tables[name] = pd.read_csv(path, encoding="utf-8-sig")
            logging.info(f"{name} loaded: {tables[name].shape}")
        logging.info("Raw data loading completed successfully")
        return tables

    except Exception as e:
        logging.error("Error occurred during data ingestion")
        raise CustomException(e, sys)


class DataIngestion:
    def __init__(self, config: DataIngestionConfig = DataIngestionConfig(),
                 validator: DataValidation = None):
        self.config = config
        self.validator = validator or DataValidation()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion component")
        try:
            tables = load_raw_data(self.config.raw_dir)
            self.validator.validate(tables)

            df = build_customer_dataset(tables)
            checks = check_target(df)
            if not checks["passed"]:
                raise ValueError(f"Target checks failed: {checks}")

            Path(self.config.raw_data_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(self.config.raw_data_path, index=False)

            # Regression target, so stratify on "did the customer buy again?".
            # Repeat buyers are rare (~5%); this keeps them in both splits.
            # The flag is only used for splitting, never saved as a feature.
            train_set, test_set = train_test_split(
                df,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=repeat_buyer_flag(df),
            )
            train_set.to_csv(self.config.train_data_path, index=False)
            test_set.to_csv(self.config.test_data_path, index=False)

            logging.info(
                f"Data ingestion completed: train {train_set.shape}, test {test_set.shape}"
            )
            return self.config.train_data_path, self.config.test_data_path

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    train_path, test_path = DataIngestion().initiate_data_ingestion()
    print("Train:", train_path)
    print("Test :", test_path)
