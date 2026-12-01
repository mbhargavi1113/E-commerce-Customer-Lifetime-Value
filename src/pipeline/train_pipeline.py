"""
E-commerce CLV — Training Pipeline (Units 4 + 5)
================================================
Approach A (first order -> 12-month CLV):
    Raw CSVs -> Validation -> Customer table (features + clv_12m)
             -> Train/Test split -> Preprocessor -> Model comparison
             -> Tuning -> Test once -> artifacts/model.pkl
Approach B (purchase history -> 12/24/36-month CLV):
    Orders -> RFM summary -> holdout check -> BG/NBD + Gamma-Gamma
           -> artifacts/history_clv_model.pkl, history_clv_predictions.csv

Run from the project root:
    python -m src.pipeline.train_pipeline
"""

import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.history_clv import HistoryCLVTrainer
from src.components.model_trainer import ModelTrainer
from src.exception import CustomException
from src.logger import logging


class TrainPipeline:
    def run(self) -> dict:
        try:
            logging.info("===== Training pipeline started =====")

            train_path, test_path = DataIngestion().initiate_data_ingestion()
            X_train, y_train, X_test, y_test = DataTransformation().initiate_data_transformation(
                train_path, test_path
            )
            print("Transformed training shape:", X_train.shape)
            print("Transformed test shape:", X_test.shape, "\n")

            results = ModelTrainer().initiate_model_trainer(X_train, y_train, X_test, y_test)
            print("\n" + results["comparison"].to_string(index=False))

            # Approach B: expected long-term value from purchase history
            print("\nApproach B (purchase history, BG/NBD + Gamma-Gamma)...")
            history = HistoryCLVTrainer().initiate_history_clv()
            check = history["holdout_check"]
            print(f"6-month holdout: predicted {check['predicted_holdout_purchases']:.0f} repeat purchases, "
                  f"actual {check['actual_holdout_purchases']:.0f}")
            print("Average expected future value per customer:",
                  {k: round(v, 2) for k, v in history["average_clv"].items()})
            results["history_clv"] = history

            logging.info("===== Training pipeline finished =====")
            return results

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    TrainPipeline().run()
