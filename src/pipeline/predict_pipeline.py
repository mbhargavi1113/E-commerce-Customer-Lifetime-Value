"""
E-commerce CLV — Prediction Pipeline (Unit 6)
=============================================
Turns ONE customer's purchase history into their expected long-term value.

    form / JSON input
        -> CustomData             checks the input and builds a 1-row DataFrame
                                  with exactly the columns the preprocessor expects
        -> preprocessor.pkl       transform() only (never fit on new customers)
        -> model.pkl              chance of buying again in the next 12 months
        -> expected value         chance x average 12-month spend of a returning customer

The two numbers that turn a chance into money come from training and are
saved in artifacts/prediction_config.json:
    avg_value_if_returning   about BRL 167
    base_rate                share of customers who buy again (about 2.5%)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    TARGET_COL,
    VALUE_COL,
)
from src.exception import CustomException
from src.logger import logging
from src.utils import load_object, save_json

PREDICTION_CONFIG_PATH = ARTIFACTS_DIR / "prediction_config.json"


# --------------------------------------------------------------------------
# Form fields: what the user types in (simple words, not model column names)
# --------------------------------------------------------------------------
# name, label, type, required, minimum, help text
NUMBER_FIELDS = [
    ("n_orders", "Number of past orders", int, True, 1, "How many times the customer has bought"),
    ("total_spend", "Total money spent (BRL)", float, True, 0.01, "All orders added together"),
    ("max_order_value", "Biggest single order (BRL)", float, True, 0.01, "Their most expensive order"),
    ("total_items", "Total items bought", int, True, 1, "Products across all orders"),
    ("n_categories", "Different product categories", int, True, 0, "e.g. 2 if they bought toys and books"),
    ("recency_days", "Days since last order", int, True, 0, "0 = bought today"),
    ("tenure_days", "Days since first order", int, True, 0, "How long they have been a customer"),
    ("avg_installments", "Average payment instalments", float, True, 1, "1 = paid in one go"),
    ("total_freight", "Total delivery charges paid (BRL)", float, True, 0, "Shipping across all orders"),
    ("avg_delivery_days", "Average delivery time (days)", float, False, 0, "Leave empty if nothing delivered yet"),
    ("late_deliveries", "Orders that arrived late", int, False, 0, "Leave empty if nothing delivered yet"),
]
CHOICE_FIELDS = [
    ("payment_type", "Payment method used most"),
    ("customer_state", "Customer's state"),
    ("top_category", "Category they spend most on"),
]


class InvalidInput(ValueError):
    """Raised when the form has missing or impossible values. Holds a list of messages."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


class CustomData:
    """One customer's purchase history -> the 15 model features as a 1-row DataFrame.

    The user gives simple facts (orders, money, days...). Three features are
    calculated from them exactly as in feature_engineering.py:
        avg_order_value     = total_spend / n_orders
        freight_ratio       = total_freight / total_spend
        late_delivery_share = late_deliveries / n_orders
    """

    def __init__(
        self,
        n_orders: int,
        total_spend: float,
        max_order_value: float,
        total_items: int,
        n_categories: int,
        recency_days: int,
        tenure_days: int,
        avg_installments: float,
        total_freight: float,
        payment_type: str,
        customer_state: str,
        top_category: str,
        avg_delivery_days: float = None,
        late_deliveries: int = None,
        **other_fields,
    ):
        self.n_orders = n_orders
        self.total_spend = total_spend
        self.max_order_value = max_order_value
        self.total_items = total_items
        self.n_categories = n_categories
        self.recency_days = recency_days
        self.tenure_days = tenure_days
        self.avg_installments = avg_installments
        self.total_freight = total_freight
        self.payment_type = payment_type
        self.customer_state = customer_state
        self.top_category = top_category
        self.avg_delivery_days = avg_delivery_days
        self.late_deliveries = late_deliveries
        # Any extra model columns given directly (course: **other_fields)
        self.other_fields = {k: v for k, v in other_fields.items() if k in FEATURE_COLUMNS}
        self.check()

    def check(self) -> None:
        """Reject values that are impossible together (the form checks single values)."""
        errors = []
        if self.max_order_value > self.total_spend + 0.01:
            errors.append("Biggest single order cannot be more than the total money spent.")
        if self.max_order_value < self.total_spend / self.n_orders - 0.01:
            errors.append("Biggest single order cannot be less than the average order "
                          f"(total spent / orders = {self.total_spend / self.n_orders:.2f}).")
        if self.total_items < self.n_orders:
            errors.append("Total items cannot be fewer than the number of orders.")
        if self.n_categories > self.total_items:
            errors.append("Different categories cannot be more than the items bought.")
        if self.recency_days > self.tenure_days:
            errors.append("Days since last order cannot be more than days since first order.")
        if self.total_freight >= self.total_spend:
            errors.append("Delivery charges must be less than the total money spent.")
        if self.late_deliveries is not None and self.late_deliveries > self.n_orders:
            errors.append("Late orders cannot be more than the number of orders.")
        if errors:
            raise InvalidInput(errors)

    def get_data_as_dataframe(self) -> pd.DataFrame:
        try:
            row = {
                "n_orders": self.n_orders,
                "recency_days": self.recency_days,
                "tenure_days": self.tenure_days,
                "total_spend": self.total_spend,
                "avg_order_value": self.total_spend / self.n_orders,
                "max_order_value": self.max_order_value,
                "total_items": self.total_items,
                "n_categories": self.n_categories,
                "avg_installments": self.avg_installments,
                "freight_ratio": self.total_freight / self.total_spend,
                "avg_delivery_days": np.nan if self.avg_delivery_days is None else self.avg_delivery_days,
                "late_delivery_share": (
                    np.nan if self.late_deliveries is None else self.late_deliveries / self.n_orders
                ),
                "payment_type": self.payment_type,
                "customer_state": self.customer_state,
                "top_category": self.top_category,
            }
            row.update(self.other_fields)
            return pd.DataFrame([row], columns=FEATURE_COLUMNS)
        except Exception as e:
            raise CustomException(e, sys)

    # Course name for the same method
    def to_dataframe(self) -> pd.DataFrame:
        return self.get_data_as_dataframe()

    @classmethod
    def from_form(cls, form, choices: dict) -> "CustomData":
        """Read and check a submitted form (any dict-like). Raises InvalidInput."""
        errors, values = [], {}
        for name, label, kind, required, minimum, _ in NUMBER_FIELDS:
            raw = str(form.get(name, "") or "").strip()
            if raw == "":
                if required:
                    errors.append(f"{label} is required.")
                values[name] = None
                continue
            try:
                number = float(raw)
                if not np.isfinite(number):
                    raise ValueError
                if kind is int:
                    if number != int(number):
                        raise ValueError
                    number = int(number)
            except ValueError:
                errors.append(f"{label} must be a {'whole number' if kind is int else 'number'}.")
                continue
            if number < minimum:
                errors.append(f"{label} must be at least {minimum}.")
                continue
            values[name] = number

        for name, label in CHOICE_FIELDS:
            raw = str(form.get(name, "") or "").strip()
            if raw not in choices.get(name, []):
                errors.append(f"Please choose a valid option for {label}.")
            values[name] = raw

        if errors:
            raise InvalidInput(errors)
        return cls(**values)


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
def build_prediction_config(train_df: pd.DataFrame) -> dict:
    """Numbers and dropdown options the app needs, all taken from the TRAINING data."""
    returning = train_df[TARGET_COL] == 1
    return {
        "avg_value_if_returning": float(train_df.loc[returning, VALUE_COL].mean()),
        "base_rate": float(train_df[TARGET_COL].mean()),
        "choices": {
            col: train_df[col].dropna().value_counts().index.astype(str).tolist()
            for col in CATEGORICAL_FEATURES
        },
    }


def save_prediction_config(train_df: pd.DataFrame, path=PREDICTION_CONFIG_PATH) -> dict:
    config = build_prediction_config(train_df)
    save_json(config, path)
    return config


def result_message(ratio: float) -> str:
    """Plain-English result, like the course's "Likely to churn" / "Likely to stay"."""
    if ratio >= 1:
        return "Likely to buy again (more than an average customer)"
    return "Unlikely to buy again (less than an average customer)"


def level_vs_average(ratio: float) -> str:
    if ratio >= 2:
        return "Much higher than an average customer"
    if ratio >= 1.25:
        return "Higher than an average customer"
    if ratio >= 0.8:
        return "About the same as an average customer"
    return "Lower than an average customer"


class PredictPipeline:
    def __init__(self, artifacts_dir=ARTIFACTS_DIR):
        artifacts_dir = Path(artifacts_dir)
        self.model_path = artifacts_dir / "model.pkl"
        self.preprocessor_path = artifacts_dir / "preprocessor.pkl"
        self.config_path = artifacts_dir / "prediction_config.json"
        self._model = self._preprocessor = self._config = None

    def _load(self) -> None:
        """Load the saved objects once and keep them in memory."""
        if self._model is None:
            self._preprocessor = load_object(self.preprocessor_path)
            self._model = load_object(self.model_path)
            with open(self.config_path) as f:
                self._config = json.load(f)
            logging.info("Prediction pipeline loaded model, preprocessor and config")

    @property
    def config(self) -> dict:
        self._load()
        return self._config

    def predict(self, features: pd.DataFrame) -> list:
        try:
            self._load()
            # transform(), NOT fit_transform(): the rules learned from the
            # training data are reused unchanged for every new customer
            X = self._preprocessor.transform(features[FEATURE_COLUMNS])
            prediction = self._model.predict(X)
            probability = self._model.predict_proba(X)[:, 1]

            avg_value = self._config["avg_value_if_returning"]
            base_rate = self._config["base_rate"]
            results = []
            for cls, prob in zip(prediction, probability):
                ratio = float(prob) / base_rate
                results.append({
                    "prediction": int(cls),              # model's Yes/No at the 50% cut
                    "probability": float(prob),          # chance of buying again (12 months)
                    "probability_pct": round(float(prob) * 100, 1),
                    "result": result_message(ratio),
                    "expected_value": float(prob) * avg_value,
                    "times_average": ratio,
                    "level": level_vs_average(ratio),
                    "avg_value_if_returning": avg_value,
                    "base_rate": base_rate,
                })
            logging.info(f"Predicted {len(results)} customer(s)")
            return results
        except Exception as e:
            raise CustomException(e, sys)
