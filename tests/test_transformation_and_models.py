"""Tests for data_transformation.py, model_evaluation.py and model_trainer.py."""

import numpy as np
import pandas as pd
import pytest

from src.components.data_transformation import DataTransformation
from src.components.model_evaluation import compute_metrics, naive_prediction, top_decile_capture
from src.components.model_trainer import ModelTrainer
from src.config.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL
from src.entity.config_entity import DataTransformationConfig, ModelTrainerConfig
from src.utils import load_object


def make_customers(n, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.random(n) * 100 for c in NUMERIC_FEATURES})
    df["payment_type"] = rng.choice(["credit_card", "boleto"], n)
    df["customer_state"] = rng.choice(["SP", "RJ", "MG"], n)
    df["product_category"] = rng.choice(["toys", "bed_bath_table", None], n)
    df[TARGET_COL] = df["first_order_value"] * 1.1 + rng.normal(0, 5, n)
    return df


@pytest.fixture
def split_files(tmp_path):
    train, test = make_customers(120, seed=1), make_customers(40, seed=2)
    test.loc[0, "customer_state"] = "AC"          # category never seen in training
    test.loc[1, "first_order_value"] = np.nan    # missing numeric value
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


def test_transformation_shapes_and_saved_preprocessor(split_files):
    cfg = DataTransformationConfig(preprocessor_path=split_files / "preprocessor.pkl")
    X_train, y_train, X_test, y_test = DataTransformation(cfg).initiate_data_transformation(
        split_files / "train.csv", split_files / "test.csv"
    )
    assert X_train.shape[0] == 120 and X_test.shape[0] == 40
    assert X_train.shape[1] == X_test.shape[1]
    assert not np.isnan(np.asarray(X_test.todense() if hasattr(X_test, "todense") else X_test)).any()

    preprocessor = load_object(cfg.preprocessor_path)
    assert preprocessor.transform(pd.read_csv(split_files / "test.csv")).shape == X_test.shape


def test_preprocessor_is_fitted_on_train_only(split_files):
    cfg = DataTransformationConfig(preprocessor_path=split_files / "p.pkl")
    DataTransformation(cfg).initiate_data_transformation(
        split_files / "train.csv", split_files / "test.csv"
    )
    scaler = load_object(cfg.preprocessor_path).named_transformers_["num"].named_steps["scaler"]
    train = pd.read_csv(split_files / "train.csv")
    assert scaler.mean_[0] == pytest.approx(train[NUMERIC_FEATURES[0]].mean())


def test_metrics_on_perfect_and_naive_predictions():
    y = np.array([10.0, 20.0, 30.0, 40.0, 500.0])
    perfect = compute_metrics(y, y)
    assert perfect["R2"] == pytest.approx(1.0) and perfect["MAE"] == 0
    assert top_decile_capture(y, y) == 1.0

    X = pd.DataFrame({"first_order_value": [10.0, np.nan, 30.0]})
    assert naive_prediction(X).tolist() == [10.0, 20.0, 30.0]


def test_model_trainer_selects_and_saves_a_model(tmp_path):
    train, test = make_customers(150, seed=3), make_customers(50, seed=4)
    pre = DataTransformation.get_data_transformer()
    X_train = pre.fit_transform(train[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    X_test = pre.transform(test[NUMERIC_FEATURES + CATEGORICAL_FEATURES])

    cfg = ModelTrainerConfig(
        model_path=tmp_path / "model.pkl",
        comparison_path=tmp_path / "comparison.csv",
        metrics_path=tmp_path / "metrics.json",
        cv_folds=2,
    )
    results = ModelTrainer(cfg).initiate_model_trainer(X_train, train[TARGET_COL], X_test, test[TARGET_COL])

    assert results["test_metrics"]["R2"] > 0.8      # target is ~linear in first_order_value
    assert cfg.model_path.exists() and cfg.comparison_path.exists()
    assert pd.read_csv(cfg.comparison_path)["selected"].sum() == 1
