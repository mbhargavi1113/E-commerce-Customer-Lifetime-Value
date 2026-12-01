"""Tests for data_transformation.py, model_evaluation.py and model_trainer.py."""

import numpy as np
import pandas as pd
import pytest

from src.components.data_transformation import DataTransformation
from src.components.model_evaluation import (
    average_value_if_returning,
    classification_metrics,
    compute_metrics,
    expected_value,
    top_decile_lift,
)
from src.components.model_trainer import ModelTrainer
from src.config.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL, VALUE_COL
from src.entity.config_entity import DataTransformationConfig, ModelTrainerConfig
from src.utils import load_object


def make_customers(n, seed=0):
    """Synthetic customers where more past orders -> more likely to buy again."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.random(n) * 100 for c in NUMERIC_FEATURES})
    df["payment_type"] = rng.choice(["credit_card", "boleto"], n)
    df["customer_state"] = rng.choice(["SP", "RJ", "MG"], n)
    df["top_category"] = rng.choice(["toys", "bed_bath_table", None], n)
    df[TARGET_COL] = (df["n_orders"] + rng.normal(0, 15, n) > 60).astype(int)
    df[VALUE_COL] = np.where(df[TARGET_COL] == 1, rng.random(n) * 200 + 50, 0.0)
    return df


@pytest.fixture
def split_files(tmp_path):
    train, test = make_customers(160, seed=1), make_customers(60, seed=2)
    test.loc[0, "customer_state"] = "AC"     # category never seen in training
    test.loc[1, "n_orders"] = np.nan         # missing numeric value
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


def test_transformation_shapes_and_saved_preprocessor(split_files):
    cfg = DataTransformationConfig(preprocessor_path=split_files / "preprocessor.pkl")
    X_train, y_train, X_test, y_test = DataTransformation(cfg).initiate_data_transformation(
        split_files / "train.csv", split_files / "test.csv"
    )
    assert X_train.shape[0] == 160 and X_test.shape[0] == 60
    assert X_train.shape[1] == X_test.shape[1]
    dense = X_test.toarray() if hasattr(X_test, "toarray") else np.asarray(X_test)
    assert not np.isnan(dense).any()
    assert set(y_train.unique()) <= {0, 1}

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


def test_metrics_and_expected_value():
    y = np.array([0, 0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert classification_metrics(y, prob)["AUC"] == pytest.approx(1.0)

    y10 = np.array([1] + [0] * 9)
    assert top_decile_lift(y10, np.arange(10, 0, -1)) == pytest.approx(10.0)   # found in the top 10%

    values, flags = np.array([0, 0, 100, 300]), np.array([0, 0, 1, 1])
    avg = average_value_if_returning(values, flags)
    assert avg == pytest.approx(200.0)
    assert expected_value([0.5, 0.1], avg).tolist() == pytest.approx([100.0, 20.0])
    assert compute_metrics([10.0, 20.0], [10.0, 20.0])["MAE"] == 0


def test_model_trainer_selects_and_saves_a_classifier(tmp_path):
    train, test = make_customers(200, seed=3), make_customers(80, seed=4)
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

    assert results["test_metrics"]["AUC"] > 0.8      # target follows n_orders closely
    assert cfg.model_path.exists() and cfg.comparison_path.exists()
    assert (pd.read_csv(cfg.comparison_path)["Selected"] == "Yes").sum() == 1
    assert len(results["test_prob"]) == 80
