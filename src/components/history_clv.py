"""
E-commerce CLV — Lifetime Value from Purchase History (Approach B)
=================================================================
Estimates each customer's EXPECTED LONG-TERM VALUE from their purchase
history, using the two classic "Buy 'Til You Die" models:

  BG/NBD (Fader, Hardie & Lee, 2005)
      How many more purchases will this customer make?
      Uses frequency (repeat purchases), recency (time of last purchase)
      and T (customer age). It also gives P(alive): the chance the
      customer has not silently left.

  Gamma-Gamma (Fader & Hardie, 2013)
      How much will each future purchase be worth?
      Uses the average value of the customer's repeat purchases.

  CLV(horizon) = sum over future months of
                 expected purchases in that month x expected value per purchase,
                 discounted (money later is worth less today).

Both models are written here with scipy, because the usual library
(`lifetimes`) is unmaintained and fails on pandas 3. They were checked against
the parameters published in the original papers on the CDNOW dataset
(see tests/test_history_clv.py).

Terms
  purchase   = all orders a customer placed on the same calendar day
  frequency  = number of REPEAT purchases (total purchases - 1)
  recency    = weeks between first and last purchase
  T          = weeks between first purchase and the end of observation
"""

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, hyp2f1

from src.components.data_ingestion import load_raw_data
from src.components.feature_engineering import build_order_table
from src.components.model_evaluation import compute_metrics
from src.config.config import (
    CLV_HORIZONS_MONTHS,
    GAMMA_GAMMA_PENALIZER,
    HISTORY_CALIBRATION_END,
    HISTORY_OBSERVATION_END,
    HISTORY_TIME_UNIT_DAYS,
    ID_COL,
    MONTHLY_DISCOUNT_RATE,
    TIMESTAMP_COL,
    WEEKS_PER_MONTH,
)
from src.entity.config_entity import HistoryCLVConfig
from src.exception import CustomException
from src.logger import logging
from src.utils import save_json, save_object


# ======================================================================
# 1. Purchase-history summary (RFM)
# ======================================================================
def daily_purchases(orders: pd.DataFrame) -> pd.DataFrame:
    """One row per customer per purchase day, with the amount paid that day."""
    df = orders[[ID_COL, TIMESTAMP_COL, "order_value"]].copy()
    df["date"] = df[TIMESTAMP_COL].dt.normalize()
    return df.groupby([ID_COL, "date"], as_index=False)["order_value"].sum()


def rfm_summary(orders: pd.DataFrame, observation_end) -> pd.DataFrame:
    """frequency / recency / T / monetary_value for every customer seen before observation_end."""
    try:
        unit = pd.Timedelta(days=HISTORY_TIME_UNIT_DAYS)
        purchases = daily_purchases(orders)
        purchases = purchases[purchases["date"] < pd.Timestamp(observation_end)]

        g = purchases.groupby(ID_COL)
        first, last = g["date"].min(), g["date"].max()
        summary = pd.DataFrame({
            "frequency": g["date"].count() - 1,
            "recency": (last - first) / unit,
            "T": (pd.Timestamp(observation_end) - first) / unit,
            "first_purchase": first,
            "total_spend": g["order_value"].sum(),
        })

        # average value of REPEAT purchases only (the first purchase is excluded,
        # as the Gamma-Gamma model requires)
        first_value = purchases.sort_values("date").groupby(ID_COL)["order_value"].first()
        repeat_spend = summary["total_spend"] - first_value.reindex(summary.index).fillna(0)
        summary["monetary_value"] = np.where(
            summary["frequency"] > 0, repeat_spend / summary["frequency"].clip(lower=1), 0.0
        )
        return summary

    except Exception as e:
        raise CustomException(e, sys)


def calibration_holdout_summary(orders, calibration_end, observation_end) -> pd.DataFrame:
    """RFM on the calibration period + what each customer actually did afterwards."""
    try:
        calib = rfm_summary(orders, calibration_end)
        purchases = daily_purchases(orders)
        holdout = purchases[(purchases["date"] >= pd.Timestamp(calibration_end))
                            & (purchases["date"] < pd.Timestamp(observation_end))]
        h = holdout.groupby(ID_COL).agg(frequency_holdout=("date", "count"),
                                        spend_holdout=("order_value", "sum"))
        calib = calib.join(h).fillna({"frequency_holdout": 0, "spend_holdout": 0.0})
        calib["duration_holdout"] = (
            (pd.Timestamp(observation_end) - pd.Timestamp(calibration_end))
            / pd.Timedelta(days=HISTORY_TIME_UNIT_DAYS)
        )
        return calib

    except Exception as e:
        raise CustomException(e, sys)


# ======================================================================
# 2. BG/NBD — how many future purchases?
# ======================================================================
class BetaGeoModel:
    """Beta-Geometric / Negative Binomial Distribution model (parameters r, alpha, a, b)."""

    def __init__(self, penalizer: float = 0.0):
        self.penalizer = penalizer
        self.params_ = None

    @staticmethod
    def _log_likelihood(params, x, t_x, T):
        r, alpha, a, b = params
        a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
        a2 = betaln(a, b + x) - betaln(a, b)
        a3 = -(r + x) * np.log(alpha + T)
        with np.errstate(divide="ignore", invalid="ignore"):
            a4 = np.where(
                x > 0,
                np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + t_x),
                -np.inf,
            )
        return a1 + a2 + np.logaddexp(a3, a4)

    def fit(self, frequency, recency, T):
        x, t_x, T = (np.asarray(v, dtype=float) for v in (frequency, recency, T))

        def objective(log_params):
            params = np.exp(log_params)
            ll = self._log_likelihood(params, x, t_x, T).sum()
            return -ll / len(x) + self.penalizer * np.sum(params ** 2)

        best = None
        for start in ([0.0, 0.0, 0.0, 0.0], [-1.0, 1.0, -0.5, 0.5]):
            res = minimize(objective, np.array(start), method="Nelder-Mead",
                           options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        r, alpha, a, b = np.exp(best.x)
        self.params_ = {"r": r, "alpha": alpha, "a": a, "b": b}
        self.log_likelihood_ = -best.fun * len(x)
        return self

    def _p(self):
        p = self.params_
        return p["r"], p["alpha"], p["a"], p["b"]

    def probability_alive(self, frequency, recency, T):
        r, alpha, a, b = self._p()
        x, t_x, T = (np.asarray(v, dtype=float) for v in (frequency, recency, T))
        with np.errstate(divide="ignore", invalid="ignore"):
            odds = np.where(
                x > 0,
                a / np.maximum(b + x - 1, 1e-12) * ((alpha + T) / (alpha + t_x)) ** (r + x),
                0.0,
            )
        return 1.0 / (1.0 + odds)

    def expected_purchases(self, t, frequency, recency, T):
        """Expected number of purchases in the next t weeks, given each customer's history."""
        r, alpha, a, b = self._p()
        x, t_x, T = (np.asarray(v, dtype=float) for v in (frequency, recency, T))
        if t == 0:
            return np.zeros_like(x)
        hyp = hyp2f1(r + x, b + x, a + b + x - 1, t / (alpha + T + t))
        numerator = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp)
        return numerator * self.probability_alive(x, t_x, T)

    def expected_purchases_new_customer(self, t):
        """Expected purchases in t weeks for a brand-new customer (population level)."""
        r, alpha, a, b = self._p()
        hyp = hyp2f1(r, b, a + b - 1, t / (alpha + t))
        return (a + b - 1) / (a - 1) * (1 - (alpha / (alpha + t)) ** r * hyp)


# ======================================================================
# 3. Gamma-Gamma — how much is each purchase worth?
# ======================================================================
class GammaGammaModel:
    """Gamma-Gamma spend model (parameters p, q, v). Fitted on repeat customers only."""

    def __init__(self, penalizer: float = 0.0):
        self.penalizer = penalizer
        self.params_ = None

    @staticmethod
    def _log_likelihood(params, x, m):
        p, q, v = params
        return (gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(v)
                + (p * x - 1) * np.log(m) + (p * x) * np.log(x) - (p * x + q) * np.log(x * m + v))

    def fit(self, frequency, monetary_value):
        x = np.asarray(frequency, dtype=float)
        m = np.asarray(monetary_value, dtype=float)
        keep = (x > 0) & (m > 0)
        x, m = x[keep], m[keep]

        def objective(log_params):
            params = np.exp(log_params)
            return -self._log_likelihood(params, x, m).sum() / len(x) + self.penalizer * np.sum(params ** 2)

        best = None
        for start in ([0.0, 0.0, 0.0], [1.0, 1.0, 2.0], [2.0, 1.5, 3.0]):
            res = minimize(objective, np.array(start), method="Nelder-Mead",
                           options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        p, q, v = np.exp(best.x)
        self.params_ = {"p": p, "q": q, "v": v}
        return self

    def population_mean(self):
        p, q, v = (self.params_[k] for k in "pqv")
        return p * v / (q - 1)

    def expected_average_value(self, frequency, monetary_value):
        """Blend of the customer's own average and the population average (more purchases -> more own)."""
        p, q, v = (self.params_[k] for k in "pqv")
        x = np.asarray(frequency, dtype=float)
        m = np.asarray(monetary_value, dtype=float)
        return (p * (v + x * m)) / (p * x + q - 1)


# ======================================================================
# 4. Putting them together
# ======================================================================
@dataclass
class HistoryCLVModel:
    bgnbd: BetaGeoModel = field(default_factory=BetaGeoModel)
    gamma_gamma: GammaGammaModel = field(default_factory=lambda: GammaGammaModel(GAMMA_GAMMA_PENALIZER))

    def fit(self, summary: pd.DataFrame):
        self.bgnbd.fit(summary["frequency"], summary["recency"], summary["T"])
        self.gamma_gamma.fit(summary["frequency"], summary["monetary_value"])
        return self

    def expected_value_per_purchase(self, summary):
        return self.gamma_gamma.expected_average_value(summary["frequency"], summary["monetary_value"])

    def expected_spend(self, summary, weeks):
        """Expected (undiscounted) spend in the next `weeks` weeks."""
        purchases = self.bgnbd.expected_purchases(weeks, summary["frequency"], summary["recency"], summary["T"])
        return purchases * self.expected_value_per_purchase(summary)

    def customer_lifetime_value(self, summary, months: int, discount_rate: float = MONTHLY_DISCOUNT_RATE):
        """Discounted expected value over the next `months` months."""
        f, r, T = summary["frequency"], summary["recency"], summary["T"]
        value = self.expected_value_per_purchase(summary)
        clv = np.zeros(len(summary))
        previous = np.zeros(len(summary))
        for month in range(1, months + 1):
            cumulative = self.bgnbd.expected_purchases(month * WEEKS_PER_MONTH, f, r, T)
            clv += (cumulative - previous) * value / (1 + discount_rate) ** month
            previous = cumulative
        return clv


def _without_top10(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if k != "Top10_capture"}


# ======================================================================
# 5. Pipeline component
# ======================================================================
class HistoryCLVTrainer:
    """Validate on a holdout period, refit on all data, predict 12/24/36-month CLV."""

    def __init__(self, config: HistoryCLVConfig = HistoryCLVConfig()):
        self.config = config

    @staticmethod
    def evaluate_holdout(orders, calibration_end=HISTORY_CALIBRATION_END,
                         observation_end=HISTORY_OBSERVATION_END):
        from sklearn.metrics import roc_auc_score

        data = calibration_holdout_summary(orders, calibration_end, observation_end)
        model = HistoryCLVModel().fit(data)
        weeks = float(data["duration_holdout"].iloc[0])

        pred_purchases = model.bgnbd.expected_purchases(weeks, data["frequency"], data["recency"], data["T"])
        pred_spend = pred_purchases * model.expected_value_per_purchase(data)


        bought = (data["frequency_holdout"] > 0).astype(int)
        results = {
            "calibration_end": str(pd.Timestamp(calibration_end).date()),
            "holdout_weeks": round(weeks, 1),
            "customers": int(len(data)),
            "repeat_customers_in_calibration": int((data["frequency"] > 0).sum()),
            "actual_holdout_purchases": float(data["frequency_holdout"].sum()),
            "predicted_holdout_purchases": float(pred_purchases.sum()),
            "actual_holdout_spend": float(data["spend_holdout"].sum()),
            "predicted_holdout_spend": float(pred_spend.sum()),
            "customers_who_bought_in_holdout": int(bought.sum()),
            "auc_will_buy_again": float(roc_auc_score(bought, pred_purchases)),
            # Top-10% capture is left out: with mostly-zero values, ties make it meaningless
            "model_spend_metrics": _without_top10(compute_metrics(data["spend_holdout"], pred_spend)),
            "zero_baseline_spend_metrics": _without_top10(
                compute_metrics(data["spend_holdout"], np.zeros(len(data)))),
        }
        return results, data.assign(pred_purchases=pred_purchases, pred_spend=pred_spend)

    def initiate_history_clv(self, orders: pd.DataFrame = None) -> dict:
        try:
            logging.info("Approach B: lifetime value from purchase history started")
            if orders is None:
                orders = build_order_table(load_raw_data())

            # 1. Honest check on data the model has not seen
            holdout_results, _ = self.evaluate_holdout(orders)
            logging.info(f"Holdout check: {holdout_results}")

            # 2. Refit on all history up to the end of the data
            summary = rfm_summary(orders, HISTORY_OBSERVATION_END)
            model = HistoryCLVModel().fit(summary)

            predictions = pd.DataFrame(index=summary.index)
            predictions["frequency"] = summary["frequency"]
            predictions["recency_weeks"] = summary["recency"].round(1)
            predictions["age_weeks"] = summary["T"].round(1)
            predictions["total_spend_so_far"] = summary["total_spend"].round(2)
            predictions["prob_alive"] = model.bgnbd.probability_alive(
                summary["frequency"], summary["recency"], summary["T"]).round(4)
            predictions["expected_purchases_12m"] = model.bgnbd.expected_purchases(
                12 * WEEKS_PER_MONTH, summary["frequency"], summary["recency"], summary["T"]).round(4)
            predictions["expected_value_per_purchase"] = model.expected_value_per_purchase(summary).round(2)
            for months in CLV_HORIZONS_MONTHS:
                predictions[f"clv_{months}m"] = model.customer_lifetime_value(summary, months).round(2)

            save_object(model, self.config.model_path)
            predictions.reset_index().to_csv(self.config.predictions_path, index=False)

            results = {
                "holdout_check": holdout_results,
                "bgnbd_params": model.bgnbd.params_,
                "gamma_gamma_params": model.gamma_gamma.params_,
                "customers": int(len(summary)),
                "repeat_customers": int((summary["frequency"] > 0).sum()),
                "average_clv": {f"{m}m": float(predictions[f"clv_{m}m"].mean()) for m in CLV_HORIZONS_MONTHS},
                "total_clv": {f"{m}m": float(predictions[f"clv_{m}m"].sum()) for m in CLV_HORIZONS_MONTHS},
            }
            save_json(results, self.config.metrics_path)
            logging.info("Approach B finished")
            results["predictions"] = predictions
            results["model"] = model
            return results

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    out = HistoryCLVTrainer().initiate_history_clv()
    print("BG/NBD params     :", {k: round(v, 4) for k, v in out["bgnbd_params"].items()})
    print("Gamma-Gamma params:", {k: round(v, 4) for k, v in out["gamma_gamma_params"].items()})
    print("Average CLV       :", {k: round(v, 2) for k, v in out["average_clv"].items()})
