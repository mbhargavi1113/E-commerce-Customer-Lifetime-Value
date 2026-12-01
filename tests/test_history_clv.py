"""Tests for src/components/history_clv.py (Approach B: value from purchase history).

The BG/NBD and Gamma-Gamma models are checked against the parameters published
in the original papers on the CDNOW dataset (tests/data/cdnow_summary.csv):
  Fader, Hardie & Lee (2005)  BG/NBD:      r=0.243, alpha=4.414, a=0.793, b=2.426, LL=-9582.4
  Fader & Hardie (2013)       Gamma-Gamma: p=6.25,  q=3.74,     v=15.44
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.components.feature_engineering import build_order_table
from src.components.history_clv import (
    BetaGeoModel,
    GammaGammaModel,
    HistoryCLVModel,
    calibration_holdout_summary,
    rfm_summary,
)
from src.config.config import ID_COL

CDNOW = Path(__file__).parent / "data" / "cdnow_summary.csv"


@pytest.fixture(scope="module")
def cdnow():
    return pd.read_csv(CDNOW)


@pytest.fixture(scope="module")
def bgnbd(cdnow):
    return BetaGeoModel().fit(cdnow["x"], cdnow["t_x"], cdnow["T"])


def test_bgnbd_matches_published_parameters(bgnbd):
    p = bgnbd.params_
    assert p["r"] == pytest.approx(0.243, abs=0.002)
    assert p["alpha"] == pytest.approx(4.414, abs=0.01)
    assert p["a"] == pytest.approx(0.793, abs=0.005)
    assert p["b"] == pytest.approx(2.426, abs=0.01)
    assert bgnbd.log_likelihood_ == pytest.approx(-9582.4, abs=0.5)


def test_bgnbd_conditional_expectation_matches_paper(bgnbd):
    # Paper example: customer with x=2, t_x=30.43, T=38.86 -> 1.226 purchases in the next 39 weeks
    assert bgnbd.expected_purchases(39, [2], [30.43], [38.86])[0] == pytest.approx(1.226, abs=0.002)


def test_probability_alive_rules(bgnbd):
    p_alive = bgnbd.probability_alive([0, 5, 5], [0, 30, 5], [38, 38, 38])
    assert p_alive[0] == 1.0                 # BG/NBD: no repeat purchase -> cannot have "died" yet
    assert p_alive[1] > p_alive[2]           # same frequency, more recent buyer is more likely alive


def test_gamma_gamma_matches_published_parameters(cdnow):
    gg = GammaGammaModel().fit(cdnow["x"], cdnow["zbar"])
    assert gg.params_["p"] == pytest.approx(6.25, abs=0.05)
    assert gg.params_["q"] == pytest.approx(3.74, abs=0.05)
    assert gg.params_["v"] == pytest.approx(15.44, abs=0.2)


def test_rfm_summary_on_synthetic_orders(raw_tables):
    orders = build_order_table(raw_tables)
    summary = rfm_summary(orders, "2018-09-01")

    b = summary.loc["B"]          # orders on 2017-02-01 (50) and 2017-06-01 (70)
    assert b["frequency"] == 1
    assert b["recency"] == pytest.approx(120 / 7)
    assert b["monetary_value"] == pytest.approx(70.0)   # repeat purchases only

    a = summary.loc["A"]          # one order
    assert a["frequency"] == 0 and a["recency"] == 0 and a["monetary_value"] == 0


def test_same_day_orders_count_as_one_purchase(raw_tables):
    orders = build_order_table(raw_tables)
    extra = orders[orders[ID_COL] == "A"].copy()
    extra["order_id"] = "oa_same_day"
    summary = rfm_summary(pd.concat([orders, extra]), "2018-09-01")
    assert summary.loc["A", "frequency"] == 0
    assert summary.loc["A", "total_spend"] == pytest.approx(200.0)


def test_calibration_holdout_split(raw_tables):
    orders = build_order_table(raw_tables)
    data = calibration_holdout_summary(orders, "2018-01-01", "2018-09-01")
    # C's second order (2018-05-01) falls in the holdout; D only appears after calibration
    assert data.loc["C", "frequency"] == 0
    assert data.loc["C", "frequency_holdout"] == 1
    assert "D" not in data.index


def test_clv_grows_with_horizon_and_is_positive(cdnow):
    summary = cdnow.rename(columns={"x": "frequency", "t_x": "recency", "zbar": "monetary_value"})
    model = HistoryCLVModel(gamma_gamma=GammaGammaModel()).fit(summary)
    clv12 = model.customer_lifetime_value(summary, 12)
    clv36 = model.customer_lifetime_value(summary, 36)
    assert (clv12 >= 0).all()
    assert (clv36 >= clv12 - 1e-9).all()
    assert np.mean(clv36) > np.mean(clv12)
