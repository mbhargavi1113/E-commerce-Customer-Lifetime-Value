"""
E-commerce CLV — Model Evaluation
=================================
Two kinds of results are measured:

1. "Will the customer buy again in the next 12 months?" (the model's target)
   AUC       how well the model ranks returning customers above the rest
             (0.5 = guessing, 1.0 = perfect). The course's main metric.
   Accuracy  share of correct Yes/No answers. Shown, but misleading here:
             saying "nobody returns" is ~97.5% accurate and useless.
   Top-10% lift
             returning customers found among the 10% the model ranks highest,
             compared with picking 10% at random (lift 2.0 = twice as many).

2. Expected long-term value (money)
   expected_value = P(buy again) x average 12-month spend of returning customers
   R2, RMSE, MAE  compare it with the money customers really spent.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from src.exception import CustomException


def top_decile_lift(y_true, scores, top_fraction: float = 0.10) -> float:
    """Returning customers caught in the top 10% by score, relative to random picking."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    k = max(1, int(round(len(y_true) * top_fraction)))
    top = np.argsort(-scores, kind="stable")[:k]
    found_share = y_true[top].sum() / max(1, y_true.sum())
    return float(found_share / top_fraction)


def classification_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    try:
        y_true = np.asarray(y_true, dtype=int)
        prob = np.asarray(prob, dtype=float)
        return {
            "AUC": float(roc_auc_score(y_true, prob)),
            "Accuracy": float(accuracy_score(y_true, (prob >= threshold).astype(int))),
            "Top10_lift": top_decile_lift(y_true, prob),
        }
    except Exception as e:
        raise CustomException(e, sys)


def compute_metrics(y_true, y_pred) -> dict:
    """Money metrics for the expected long-term value."""
    try:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        return {
            "R2": float(r2_score(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
        }
    except Exception as e:
        raise CustomException(e, sys)


def average_value_if_returning(values, flags) -> float:
    """Average 12-month spend of the customers who did come back (learned on TRAIN only)."""
    values = np.asarray(values, dtype=float)
    flags = np.asarray(flags, dtype=int)
    return float(values[flags == 1].mean())


def expected_value(prob, avg_value_if_returning: float) -> np.ndarray:
    """Expected long-term (12-month) value = chance of returning x what a returning customer spends."""
    return np.asarray(prob, dtype=float) * avg_value_if_returning


def metrics_table(results: dict) -> pd.DataFrame:
    """{name: metrics_dict} -> DataFrame, rounded."""
    return pd.DataFrame(results).T.round(4)
