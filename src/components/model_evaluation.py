"""
E-commerce CLV — Model Evaluation
=================================
Metrics used throughout the project:

  R2    share of CLV variation explained (higher is better, used for CV and tuning)
  RMSE  typical error in R$, punishes big misses on high-value customers
  MAE   average error in R$, easy to explain to a business audience
  Top-10% capture
        of the customers who REALLY end up in the top 10% by CLV, what share
        does the model also place in its top 10%? This is the business question
        CLV answers: "who are our most valuable customers?"

Every model is also compared to the naive rule  CLV = first order value,
because ~95% of Olist customers never buy again.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.exception import CustomException


def top_decile_capture(y_true, y_pred, top_fraction: float = 0.10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    k = max(1, int(round(len(y_true) * top_fraction)))
    true_top = set(np.argsort(-y_true, kind="stable")[:k])
    pred_top = set(np.argsort(-y_pred, kind="stable")[:k])
    return len(true_top & pred_top) / k


def compute_metrics(y_true, y_pred) -> dict:
    try:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        return {
            "R2": float(r2_score(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "Top10_capture": float(top_decile_capture(y_true, y_pred)),
        }
    except Exception as e:
        raise CustomException(e, sys)


def naive_prediction(X: pd.DataFrame) -> np.ndarray:
    """The rule every model must beat: 12-month CLV = first order value."""
    return X["first_order_value"].fillna(X["first_order_value"].median()).to_numpy()


def metrics_table(results: dict) -> pd.DataFrame:
    """{name: metrics_dict} -> DataFrame sorted by R2 (best first)."""
    return pd.DataFrame(results).T.sort_values("R2", ascending=False).round(4)
