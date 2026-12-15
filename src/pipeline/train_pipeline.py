"""
E-commerce CLV — Training Pipeline (Units 4 + 5)
================================================
    Raw CSVs -> Validation -> Customer table
             (purchase history before the cut-off + what happens in the 12 months after)
             -> Train/Test split -> Preprocessor -> Model comparison (CV AUC)
             -> Tuning -> Test once -> artifacts/model.pkl
             -> Expected long-term value = P(buy again) x average spend of returning customers
             -> artifacts/prediction_config.json (used by the web app, Unit 6)

Run from the project root:
    python -m src.pipeline.train_pipeline
"""

import sys

import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_evaluation import (
    average_value_if_returning,
    compute_metrics,
    expected_value,
)
from src.components.model_trainer import ModelTrainer
from src.config.config import METRICS_DIR, TARGET_COL, VALUE_COL
from src.pipeline.predict_pipeline import save_prediction_config
from src.exception import CustomException
from src.logger import logging
from src.utils import save_json


class TrainPipeline:
    def run(self) -> dict:
        try:
            logging.info("===== Training pipeline started =====")

            # Unit 4
            train_path, test_path = DataIngestion().initiate_data_ingestion()
            X_train, y_train, X_test, y_test = DataTransformation().initiate_data_transformation(
                train_path, test_path
            )
            print("Transformed training shape:", X_train.shape)
            print("Transformed test shape:", X_test.shape, "\n")

            # Unit 5
            results = ModelTrainer().initiate_model_trainer(X_train, y_train, X_test, y_test)
            print(results["comparison"].to_string(index=False))

            # Expected long-term value on the test customers
            train_df, test_df = pd.read_csv(train_path), pd.read_csv(test_path)
            avg_value = average_value_if_returning(train_df[VALUE_COL], train_df[TARGET_COL])
            predicted_value = expected_value(results["test_prob"], avg_value)
            value_metrics = compute_metrics(test_df[VALUE_COL], predicted_value)
            print(f"\nAverage 12-month spend of a returning customer (train): {avg_value:.2f}")
            print("Expected-value metrics on test:", {k: round(v, 4) for k, v in value_metrics.items()})
            print(f"Predicted total for test customers: {predicted_value.sum():,.0f} "
                  f"vs actual {test_df[VALUE_COL].sum():,.0f}")

            save_json({
                "avg_value_if_returning": avg_value,
                "value_metrics": value_metrics,
                "predicted_total_test": float(predicted_value.sum()),
                "actual_total_test": float(test_df[VALUE_COL].sum()),
            }, METRICS_DIR / "expected_value_metrics.json")
            results["value_metrics"] = value_metrics

            # Unit 6: numbers the web app needs (average spend, base rate, dropdown options)
            save_prediction_config(train_df)

            logging.info("===== Training pipeline finished =====")
            return results

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    TrainPipeline().run()
