"""Tests for src/components/feature_engineering.py: target correctness and no leakage."""

import pandas as pd
import pytest

from src.components.feature_engineering import (
    build_customer_dataset,
    check_target,
    repeat_buyer_flag,
)
from src.config.config import FEATURE_COLUMNS, ID_COL, TARGET_COL

CUTOFF = pd.Timestamp("2017-09-01")


@pytest.fixture
def dataset(raw_tables):
    return build_customer_dataset(raw_tables, first_order_cutoff=CUTOFF).set_index(ID_COL)


def test_one_row_per_customer_and_late_customers_excluded(dataset):
    assert sorted(dataset.index) == ["A", "B", "C", "E"]   # D joined after the cutoff


def test_clv_includes_repeat_orders_inside_window(dataset):
    assert dataset.loc["A", TARGET_COL] == pytest.approx(100.0)
    assert dataset.loc["B", TARGET_COL] == pytest.approx(120.0)


def test_orders_after_12_months_are_not_counted(dataset):
    assert dataset.loc["C", TARGET_COL] == pytest.approx(80.0)


def test_canceled_orders_are_ignored(dataset):
    # E's canceled R$1000 order is neither the first order nor part of CLV
    assert dataset.loc["E", "first_order_value"] == pytest.approx(30.0)
    assert dataset.loc["E", TARGET_COL] == pytest.approx(30.0)


def test_features_come_from_first_order_only(dataset):
    # B's second order (credit_card, 3 installments) must not leak into features
    assert dataset.loc["B", "first_order_value"] == pytest.approx(50.0)
    assert dataset.loc["B", "payment_type"] == "boleto"
    assert dataset.loc["B", "payment_installments"] == 1


def test_missing_category_is_not_borrowed_from_later_order(dataset):
    # C's first product has no category; it must stay missing (imputed later)
    assert pd.isna(dataset.loc["C", "product_category"])


def test_adding_a_future_order_does_not_change_features(raw_tables):
    before = build_customer_dataset(raw_tables, first_order_cutoff=CUTOFF).set_index(ID_COL)

    raw_tables["customers"] = pd.concat([raw_tables["customers"], pd.DataFrame(
        {"customer_id": ["a2"], "customer_unique_id": ["A"], "customer_state": ["SP"]})])
    raw_tables["orders"] = pd.concat([raw_tables["orders"], pd.DataFrame(
        {"order_id": ["oa2"], "customer_id": ["a2"], "order_status": ["delivered"],
         "order_purchase_timestamp": ["2017-05-01 10:00:00"]})])
    raw_tables["order_items"] = pd.concat([raw_tables["order_items"], pd.DataFrame(
        {"order_id": ["oa2"], "order_item_id": [1], "product_id": ["p2"], "seller_id": ["s2"],
         "price": [500.0], "freight_value": [20.0]})])
    raw_tables["payments"] = pd.concat([raw_tables["payments"], pd.DataFrame(
        {"order_id": ["oa2"], "payment_sequential": [1], "payment_type": ["voucher"],
         "payment_installments": [5], "payment_value": [520.0]})])

    after = build_customer_dataset(raw_tables, first_order_cutoff=CUTOFF).set_index(ID_COL)

    pd.testing.assert_series_equal(before.loc["A", FEATURE_COLUMNS], after.loc["A", FEATURE_COLUMNS])
    assert after.loc["A", TARGET_COL] == pytest.approx(620.0)   # only the target changes


def test_target_checks_and_repeat_flag(dataset):
    df = dataset.reset_index()
    checks = check_target(df)
    assert checks["passed"]
    assert repeat_buyer_flag(df).tolist() == [0, 1, 0, 0]   # only B bought again in 12 months
