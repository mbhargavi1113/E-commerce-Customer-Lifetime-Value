"""
E-commerce CLV — Data Transformation (Unit 4)
=============================================
ColumnTransformer:
  numeric      -> median imputation  + StandardScaler
  categorical  -> most-frequent imputation + OneHotEncoder(handle_unknown="ignore")

Fitted on the TRAINING split only, then applied unchanged to the test
split, and saved to artifacts/preprocessor.pkl for reuse in Unit 6.
Column lists come from config.py, not from dtypes. (pandas 3 reads text as
'str', not 'object', which would silently break dtype-based selection.)
"""

import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL
from src.entity.config_entity import DataTransformationConfig
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


class DataTransformation:
    def __init__(self, config: DataTransformationConfig = DataTransformationConfig()):
        self.config = config

    @staticmethod
    def get_data_transformer(numeric_cols=NUMERIC_FEATURES,
                             categorical_cols=CATEGORICAL_FEATURES) -> ColumnTransformer:
        try:
            numeric_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            categorical_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ])
            return ColumnTransformer(transformers=[
                ("num", numeric_pipeline, list(numeric_cols)),
                ("cat", categorical_pipeline, list(categorical_cols)),
            ])
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info(f"Read train {train_df.shape} and test {test_df.shape}")

            feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
            X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
            X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

            preprocessor = self.get_data_transformer()
            X_train_arr = preprocessor.fit_transform(X_train)   # learn on train only
            X_test_arr = preprocessor.transform(X_test)         # reuse on test

            save_object(preprocessor, self.config.preprocessor_path)
            logging.info(f"Transformation done: X_train {X_train_arr.shape}, X_test {X_test_arr.shape}")

            return X_train_arr, y_train, X_test_arr, y_test

        except Exception as e:
            raise CustomException(e, sys)
