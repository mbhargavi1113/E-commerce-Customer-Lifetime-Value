"""Tests for the Unit 6 prediction pipeline and the Flask app."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.components.data_transformation import DataTransformation
from src.config.config import ARTIFACTS_DIR, FEATURE_COLUMNS, TARGET_COL, VALUE_COL
from src.pipeline.predict_pipeline import (
    CustomData,
    InvalidInput,
    PredictPipeline,
    build_prediction_config,
)
from src.utils import save_json, save_object

CHOICES = {
    "payment_type": ["credit_card", "boleto"],
    "customer_state": ["SP", "RJ"],
    "top_category": ["bed_bath_table", "toys"],
}

GOOD_FORM = {
    "n_orders": "3", "total_spend": "450", "max_order_value": "220", "total_items": "5",
    "n_categories": "2", "recency_days": "15", "tenure_days": "300", "avg_installments": "4",
    "total_freight": "45", "avg_delivery_days": "7", "late_deliveries": "1",
    "payment_type": "credit_card", "customer_state": "SP", "top_category": "bed_bath_table",
}


def test_form_becomes_the_15_model_features():
    df = CustomData.from_form(GOOD_FORM, CHOICES).to_dataframe()
    assert list(df.columns) == FEATURE_COLUMNS and len(df) == 1
    row = df.iloc[0]
    assert row["avg_order_value"] == pytest.approx(150.0)        # 450 / 3
    assert row["freight_ratio"] == pytest.approx(0.1)            # 45 / 450
    assert row["late_delivery_share"] == pytest.approx(1 / 3)    # 1 late of 3


def test_optional_delivery_fields_can_be_empty():
    form = dict(GOOD_FORM, avg_delivery_days="", late_deliveries="")
    row = CustomData.from_form(form, CHOICES).get_data_as_dataframe().iloc[0]
    assert np.isnan(row["avg_delivery_days"]) and np.isnan(row["late_delivery_share"])


def test_missing_and_invalid_values_are_rejected():
    form = dict(GOOD_FORM, n_orders="2.5", total_spend="", avg_delivery_days="abc",
                avg_installments="0", top_category="not_a_category")
    with pytest.raises(InvalidInput) as err:
        CustomData.from_form(form, CHOICES)
    text = " ".join(err.value.errors)
    for expected in ["whole number", "required", "must be a number", "at least", "valid option"]:
        assert expected in text


def test_impossible_combinations_are_rejected():
    form = dict(GOOD_FORM, max_order_value="500", total_items="2", recency_days="400",
                total_freight="460", late_deliveries="4")
    with pytest.raises(InvalidInput) as err:
        CustomData.from_form(form, CHOICES)
    assert len(err.value.errors) >= 5


@pytest.fixture
def tiny_artifacts(tmp_path):
    """A small preprocessor + model trained on synthetic customers, saved like the real ones."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({c: rng.random(n) * 10 for c in FEATURE_COLUMNS[:12]})
    df["payment_type"] = rng.choice(CHOICES["payment_type"], n)
    df["customer_state"] = rng.choice(CHOICES["customer_state"], n)
    df["top_category"] = rng.choice(CHOICES["top_category"], n)
    df[TARGET_COL] = (df["n_orders"] > 7).astype(int)
    df[VALUE_COL] = np.where(df[TARGET_COL] == 1, 100.0, 0.0)

    preprocessor = DataTransformation.get_data_transformer()
    model = LogisticRegression(max_iter=1000).fit(
        preprocessor.fit_transform(df[FEATURE_COLUMNS]), df[TARGET_COL]
    )
    save_object(preprocessor, tmp_path / "preprocessor.pkl")
    save_object(model, tmp_path / "model.pkl")
    save_json(build_prediction_config(df), tmp_path / "prediction_config.json")
    return tmp_path


def test_prediction_gives_chance_and_expected_value(tiny_artifacts):
    pipeline = PredictPipeline(artifacts_dir=tiny_artifacts)
    assert pipeline.config["avg_value_if_returning"] == pytest.approx(100.0)

    features = CustomData.from_form(GOOD_FORM, CHOICES).get_data_as_dataframe()
    result = pipeline.predict(features)[0]
    assert 0 <= result["probability"] <= 1
    assert result["expected_value"] == pytest.approx(result["probability"] * 100.0)
    assert result["prediction"] in (0, 1)
    assert result["probability_pct"] == round(result["probability"] * 100, 1)
    assert result["result"].startswith(("Likely", "Unlikely"))


def test_unseen_category_does_not_crash(tiny_artifacts):
    """OneHotEncoder(handle_unknown='ignore') must cope with a value never seen in training."""
    features = CustomData.from_form(GOOD_FORM, CHOICES).get_data_as_dataframe()
    features.loc[0, "customer_state"] = "AC"
    result = PredictPipeline(artifacts_dir=tiny_artifacts).predict(features)[0]
    assert 0 <= result["probability"] <= 1


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "model.pkl").exists() or not (ARTIFACTS_DIR / "prediction_config.json").exists(),
    reason="trained artifacts not available",
)
def test_flask_app_pages():
    from app import app, pipeline

    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/health").get_json() == {"status": "ok"}

    choices = pipeline.config["choices"]
    form = dict(GOOD_FORM, payment_type=choices["payment_type"][0],
                customer_state=choices["customer_state"][0], top_category=choices["top_category"][0])
    good = client.post("/predict", data=form)
    assert good.status_code == 200 and b"BRL" in good.data

    bad = client.post("/predict", data=dict(form, n_orders="", total_spend="abc"))
    assert bad.status_code == 400 and b"Please fix these" in bad.data

    api = client.post("/api/predict", json=form).get_json()
    assert 0 <= api["probability"] <= 1
