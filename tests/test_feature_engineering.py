"""Tests for src/components/feature_engineering.py: correct targets and no leakage."""

import pandas as pd
import pytest

from src.components.feature_engineering import build_customer_dataset, check_target
from src.config.config import FEATURE_COLUMNS, ID_COL, TARGET_COL, VALUE_COL

CUTOFF = pd.Timestamp("2017-05-01")


@pytest.fixture
def dataset(raw_tables):
    return build_customer_dataset(raw_tables, cutoff_date=CUTOFF).set_index(ID_COL)


def test_only_customers_with_history_before_cutoff(dataset):
    assert sorted(dataset.index) == ["A", "B", "C", "E"]   # D's first order is after the cut-off


def test_history_features(dataset):
    b = dataset.loc["B"]
    assert b["n_orders"] == 1                         # only the 2017-02-01 order is history
    assert b["total_spend"] == pytest.approx(50.0)
    assert b["recency_days"] == (CUTOFF - pd.Timestamp("2017-02-01 09:00")).days
    assert b["payment_type"] == "boleto"


def test_future_targets(dataset):
    assert dataset.loc["B", TARGET_COL] == 1 and dataset.loc["B", VALUE_COL] == pytest.approx(70.0)
    assert dataset.loc["A", TARGET_COL] == 0 and dataset.loc["A", VALUE_COL] == 0


def test_orders_after_the_12_month_window_are_not_counted(dataset):
    assert dataset.loc["C", TARGET_COL] == 0          # C's next order is exactly 12 months later


def test_canceled_orders_are_ignored(dataset):
    assert dataset.loc["E", "n_orders"] == 1
    assert dataset.loc["E", "total_spend"] == pytest.approx(30.0)


def test_delivery_known_only_before_cutoff(dataset):
    assert dataset.loc["A", "late_delivery_share"] == 1.0     # arrived after the estimate
    assert dataset.loc["A", "avg_delivery_days"] == 15
    assert pd.isna(dataset.loc["E", "avg_delivery_days"])     # E's parcel arrived after the cut-off


def test_adding_a_future_order_changes_only_the_targets(raw_tables):
    before = build_customer_dataset(raw_tables, cutoff_date=CUTOFF).set_index(ID_COL)

    raw_tables["customers"] = pd.concat([raw_tables["customers"], pd.DataFrame(
        {"customer_id": ["a2"], "customer_unique_id": ["A"], "customer_state": ["SP"]})])
    raw_tables["orders"] = pd.concat([raw_tables["orders"], pd.DataFrame(
        {"order_id": ["oa2"], "customer_id": ["a2"], "order_status": ["delivered"],
         "order_purchase_timestamp": ["2017-08-01 10:00:00"],
         "order_delivered_customer_date": ["2017-08-05 10:00:00"],
         "order_estimated_delivery_date": ["2017-08-10 00:00:00"]})])
    raw_tables["order_items"] = pd.concat([raw_tables["order_items"], pd.DataFrame(
        {"order_id": ["oa2"], "order_item_id": [1], "product_id": ["p2"], "seller_id": ["s2"],
         "price": [500.0], "freight_value": [20.0]})])
    raw_tables["payments"] = pd.concat([raw_tables["payments"], pd.DataFrame(
        {"order_id": ["oa2"], "payment_sequential": [1], "payment_type": ["voucher"],
         "payment_installments": [5], "payment_value": [520.0]})])

    after = build_customer_dataset(raw_tables, cutoff_date=CUTOFF).set_index(ID_COL)

    pd.testing.assert_series_equal(before.loc["A", FEATURE_COLUMNS], after.loc["A", FEATURE_COLUMNS])
    assert after.loc["A", TARGET_COL] == 1 and after.loc["A", VALUE_COL] == pytest.approx(520.0)


def test_target_checks(dataset):
    checks = check_target(dataset.reset_index())
    assert checks["passed"]
    assert checks["buy_again_rate"] == pytest.approx(0.25)
