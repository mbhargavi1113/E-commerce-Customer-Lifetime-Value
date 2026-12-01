"""
E-commerce CLV — Feature Engineering & Target Generation
========================================================
Turns the raw order/item/payment tables into ONE row per customer:

    first-order features  +  clv_12m (target)

Steps
  1. build_order_table()      one row per order (value, items, freight, category...)
  2. build_customer_dataset() first order per customer -> features,
                              12-month spend from that first order -> target
  3. check_target()           sanity checks on the generated target

Leakage rule: a feature may only use information available on the day of
the customer's first order. Later orders only ever appear in the target.
"""

import sys

import numpy as np
import pandas as pd

from src.config.config import (
    CLV_WINDOW_DAYS,
    EXCLUDED_STATUSES,
    FEATURE_COLUMNS,
    FIRST_ORDER_CUTOFF,
    ID_COL,
    REPEAT_TOLERANCE,
    TARGET_COL,
    TIMESTAMP_COL,
)
from src.exception import CustomException
from src.logger import logging


def build_order_table(tables: dict) -> pd.DataFrame:
    """One row per revenue-generating order, with its customer and summaries."""
    try:
        customers = tables["customers"]
        orders = tables["orders"].copy()
        items = tables["order_items"]
        payments = tables["payments"]
        products = tables["products"].merge(
            tables["category_translation"], on="product_category_name", how="left"
        )

        # Dates arrive as text
        orders[TIMESTAMP_COL] = pd.to_datetime(orders[TIMESTAMP_COL], errors="coerce")
        orders = orders.dropna(subset=[TIMESTAMP_COL])
        orders = orders[~orders["order_status"].isin(EXCLUDED_STATUSES)]

        orders = orders.merge(
            customers[["customer_id", ID_COL, "customer_state"]],
            on="customer_id", how="left",
        )

        payment_summary = payments.groupby("order_id").agg(
            order_value=("payment_value", "sum"),
            payment_installments=("payment_installments", "max"),
        )
        main_payment_type = (
            payments.sort_values("payment_sequential")
            .groupby("order_id")["payment_type"].first()
        )

        items = items.merge(
            products[["product_id", "product_category_name_english"]],
            on="product_id", how="left",
        )
        item_summary = items.groupby("order_id").agg(
            n_items=("order_item_id", "count"),
            n_sellers=("seller_id", "nunique"),
            freight_value=("freight_value", "sum"),
            max_item_price=("price", "max"),
        )
        # category of the most expensive item in the order
        main_category = (
            items.sort_values("price", ascending=False)
            .groupby("order_id")["product_category_name_english"].first()
            .rename("product_category")
        )

        order_table = (
            orders.set_index("order_id")
            .join(payment_summary)
            .join(main_payment_type)
            .join(item_summary)
            .join(main_category)
            .reset_index()
            .sort_values([TIMESTAMP_COL, "order_id"])  # order_id breaks ties -> reproducible
        )
        logging.info(f"Order table built: {order_table.shape}")
        return order_table

    except Exception as e:
        raise CustomException(e, sys)


def build_customer_dataset(
    tables: dict,
    first_order_cutoff: pd.Timestamp = FIRST_ORDER_CUTOFF,
    window_days: int = CLV_WINDOW_DAYS,
) -> pd.DataFrame:
    """One row per customer: first-order features + clv_12m target."""
    try:
        orders = build_order_table(tables)

        # ---- first order of every customer = feature row ----------------
        # drop_duplicates keeps the WHOLE first row. groupby().first() would skip
        # missing values column by column and could borrow a value from a later order.
        first = orders.drop_duplicates(subset=ID_COL, keep="first")
        first = first[first[TIMESTAMP_COL] < first_order_cutoff].copy()

        # ---- target: spend in the window starting at the first order -----
        window = orders.merge(
            first[[ID_COL, TIMESTAMP_COL]].rename(columns={TIMESTAMP_COL: "first_purchase"}),
            on=ID_COL,
        )
        in_window = window[TIMESTAMP_COL] < window["first_purchase"] + pd.Timedelta(days=window_days)
        clv = window[in_window].groupby(ID_COL)["order_value"].sum().rename(TARGET_COL)

        # ---- features ----------------------------------------------------
        ts = first[TIMESTAMP_COL]
        df = pd.DataFrame({
            ID_COL: first[ID_COL],
            "first_order_value": first["order_value"],
            "n_items": first["n_items"],
            "n_sellers": first["n_sellers"],
            "freight_value": first["freight_value"],
            "freight_ratio": first["freight_value"] / first["order_value"].replace(0, np.nan),
            "max_item_price": first["max_item_price"],
            "payment_installments": first["payment_installments"],
            "purchase_month": ts.dt.month,
            "purchase_dayofweek": ts.dt.dayofweek,
            "purchase_hour": ts.dt.hour,
            "is_weekend": (ts.dt.dayofweek >= 5).astype(int),
            "payment_type": first["payment_type"],
            "customer_state": first["customer_state"],
            "product_category": first["product_category"],
        })
        df = df.merge(clv, left_on=ID_COL, right_index=True, how="left")
        # only order has no payment record -> spent nothing
        df[TARGET_COL] = df[TARGET_COL].fillna(0.0)

        df = df[[ID_COL] + FEATURE_COLUMNS + [TARGET_COL]].reset_index(drop=True)
        logging.info(
            f"Customer dataset built: {df.shape[0]} customers "
            f"(first order before {pd.Timestamp(first_order_cutoff).date()})"
        )
        return df

    except Exception as e:
        raise CustomException(e, sys)


def repeat_buyer_flag(df: pd.DataFrame) -> pd.Series:
    """1 if the customer spent more than their first order within 12 months."""
    return (df[TARGET_COL] > df["first_order_value"].fillna(0) + REPEAT_TOLERANCE).astype(int)


def check_target(df: pd.DataFrame) -> dict:
    """Sanity checks on the generated target (used by notebook 04 and tests)."""
    first_value = df["first_order_value"].fillna(0)
    checks = {
        "n_customers": int(len(df)),
        "one_row_per_customer": bool(df[ID_COL].is_unique),
        "no_negative_clv": bool((df[TARGET_COL] >= 0).all()),
        # the window always contains the first order, so CLV can never be smaller
        "clv_at_least_first_order": bool((df[TARGET_COL] + REPEAT_TOLERANCE >= first_value).all()),
        "repeat_buyer_rate": float(repeat_buyer_flag(df).mean()),
    }
    checks["passed"] = all(
        checks[k] for k in ["one_row_per_customer", "no_negative_clv", "clv_at_least_first_order"]
    )
    return checks
