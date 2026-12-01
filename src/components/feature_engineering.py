"""
E-commerce CLV — Feature Engineering & Target Generation
========================================================
Problem statement: predict the expected long-term value of a customer
based on their PURCHASE HISTORY and BEHAVIOUR.

    |------ history window ------|---- future window (12 months) ----|
  first order               CUT-OFF DATE                         data end
                           (2017-09-01)                         (2018-09-01)

  features  = what each customer did BEFORE the cut-off (purchase history + behaviour)
  targets   = what the same customer does in the 12 months AFTER it
      will_buy_again   : 1 if they buy at least once more, else 0  (the model's target)
      future_value_12m : how much money they spend                  (the long-term value)

Steps
  1. build_order_table()      one row per order (value, items, freight, delivery...)
  2. build_customer_dataset() one row per customer: history features + targets
  3. check_target()           sanity checks on the generated targets

Leakage rule: a feature may only use information available on the cut-off date.
"""

import sys

import numpy as np
import pandas as pd

from src.config.config import (
    CUTOFF_DATE,
    EXCLUDED_STATUSES,
    FEATURE_COLUMNS,
    FUTURE_WINDOW_MONTHS,
    ID_COL,
    TARGET_COL,
    TIMESTAMP_COL,
    VALUE_COL,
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
        for col in [TIMESTAMP_COL, "order_delivered_customer_date", "order_estimated_delivery_date"]:
            orders[col] = pd.to_datetime(orders[col], errors="coerce")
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
            freight_value=("freight_value", "sum"),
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


def _most_common(values: pd.Series):
    values = values.dropna()
    return values.mode().iat[0] if len(values) else np.nan


def build_customer_dataset(
    tables: dict,
    cutoff_date: pd.Timestamp = CUTOFF_DATE,
    future_months: int = FUTURE_WINDOW_MONTHS,
) -> pd.DataFrame:
    """One row per customer seen before the cut-off: history features + future targets."""
    try:
        cutoff = pd.Timestamp(cutoff_date)
        future_end = cutoff + pd.DateOffset(months=future_months)
        orders = build_order_table(tables)

        history = orders[orders[TIMESTAMP_COL] < cutoff].copy()
        future = orders[(orders[TIMESTAMP_COL] >= cutoff) & (orders[TIMESTAMP_COL] < future_end)]

        # Delivery facts are only known if the parcel arrived BEFORE the cut-off
        delivered = history["order_delivered_customer_date"] < cutoff
        history["delivery_days"] = np.where(
            delivered,
            (history["order_delivered_customer_date"] - history[TIMESTAMP_COL]).dt.days,
            np.nan,
        )
        history["late"] = np.where(
            delivered,
            (history["order_delivered_customer_date"] > history["order_estimated_delivery_date"]).astype(float),
            np.nan,
        )

        g = history.groupby(ID_COL)
        df = pd.DataFrame({
            "n_orders": g["order_id"].nunique(),
            "recency_days": (cutoff - g[TIMESTAMP_COL].max()).dt.days,
            "tenure_days": (cutoff - g[TIMESTAMP_COL].min()).dt.days,
            "total_spend": g["order_value"].sum(min_count=1),
            "avg_order_value": g["order_value"].mean(),
            "max_order_value": g["order_value"].max(),
            "total_items": g["n_items"].sum(min_count=1),
            "n_categories": g["product_category"].nunique(),
            "avg_installments": g["payment_installments"].mean(),
            "freight_ratio": g["freight_value"].sum(min_count=1) / g["order_value"].sum(min_count=1).replace(0, np.nan),
            "avg_delivery_days": g["delivery_days"].mean(),
            "late_delivery_share": g["late"].mean(),
            "payment_type": g["payment_type"].agg(_most_common),
            "customer_state": g["customer_state"].agg(_most_common),
            # category the customer spent the most money on
            "top_category": (
                history.groupby([ID_COL, "product_category"])["order_value"].sum()
                .reset_index().sort_values([ID_COL, "order_value"], ascending=[True, False])
                .drop_duplicates(ID_COL).set_index(ID_COL)["product_category"]
            ),
        })

        # ---- targets: the 12 months AFTER the cut-off ---------------------
        df[VALUE_COL] = future.groupby(ID_COL)["order_value"].sum().reindex(df.index).fillna(0.0)
        df[TARGET_COL] = future.groupby(ID_COL)["order_id"].nunique().reindex(df.index).fillna(0).gt(0).astype(int)

        df = df.reset_index().rename(columns={"index": ID_COL})
        df = df[[ID_COL] + FEATURE_COLUMNS + [VALUE_COL, TARGET_COL]]
        logging.info(
            f"Customer dataset built: {len(df)} customers with history before {cutoff.date()}, "
            f"{df[TARGET_COL].mean():.2%} buy again in the next {future_months} months"
        )
        return df

    except Exception as e:
        raise CustomException(e, sys)


def check_target(df: pd.DataFrame) -> dict:
    """Sanity checks on the generated targets (used by notebook 03 and tests)."""
    checks = {
        "n_customers": int(len(df)),
        "one_row_per_customer": bool(df[ID_COL].is_unique),
        "no_negative_value": bool((df[VALUE_COL] >= 0).all()),
        # anyone who spent money in the future window must be flagged as buying again
        "flag_matches_value": bool(((df[VALUE_COL] > 0) <= (df[TARGET_COL] == 1)).all()),
        "buy_again_rate": float(df[TARGET_COL].mean()),
    }
    checks["passed"] = all(checks[k] for k in ["one_row_per_customer", "no_negative_value", "flag_matches_value"])
    return checks
