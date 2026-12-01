"""
Shared test fixtures: a tiny synthetic Olist-shaped dataset, so the tests
run anywhere (including CI) without downloading the real Kaggle files.

Tests use a cut-off of 2017-05-01 and a 12-month future window (to 2018-05-01).

Customers
  A  one order 2017-01-10 (history)                     -> buys again: 0, future value 0
  B  2017-02-01 (history) + 2017-06-01 (future, 70)     -> buys again: 1, future value 70
  C  2017-03-01 (history) + 2018-05-01 (after window)   -> buys again: 0, future value 0
  D  first order 2018-01-05 (no history)                -> not in the dataset
  E  canceled 2017-01-15 + real 2017-04-01 (history)    -> canceled order ignored
"""

import pandas as pd
import pytest


@pytest.fixture
def raw_tables():
    customers = pd.DataFrame({
        "customer_id": ["a1", "b1", "b2", "c1", "c2", "d1", "e1", "e2"],
        "customer_unique_id": ["A", "B", "B", "C", "C", "D", "E", "E"],
        "customer_state": ["SP", "RJ", "RJ", "MG", "MG", "SP", "BA", "BA"],
    })
    orders = pd.DataFrame({
        "order_id": ["oa1", "ob1", "ob2", "oc1", "oc2", "od1", "oe1", "oe2"],
        "customer_id": ["a1", "b1", "b2", "c1", "c2", "d1", "e1", "e2"],
        "order_status": ["delivered"] * 6 + ["canceled", "delivered"],
        "order_purchase_timestamp": [
            "2017-01-10 10:00:00", "2017-02-01 09:00:00", "2017-06-01 20:00:00",
            "2017-03-01 12:00:00", "2018-05-01 12:00:00", "2018-01-05 08:00:00",
            "2017-01-15 11:00:00", "2017-04-01 15:00:00",
        ],
        # A's parcel arrives late; E's parcel arrives AFTER the cut-off (must be ignored)
        "order_delivered_customer_date": [
            "2017-01-25 10:00:00", "2017-02-08 09:00:00", "2017-06-10 20:00:00",
            "2017-03-06 12:00:00", "2018-05-09 12:00:00", "2018-01-12 08:00:00",
            None, "2017-05-20 15:00:00",
        ],
        "order_estimated_delivery_date": [
            "2017-01-20 00:00:00", "2017-02-15 00:00:00", "2017-06-20 00:00:00",
            "2017-03-15 00:00:00", "2018-05-20 00:00:00", "2018-01-20 00:00:00",
            "2017-01-30 00:00:00", "2017-04-15 00:00:00",
        ],
    })
    order_items = pd.DataFrame({
        "order_id": ["oa1", "ob1", "ob2", "oc1", "oc2", "od1", "oe1", "oe2"],
        "order_item_id": [1] * 8,
        "product_id": ["p1", "p2", "p1", "p3", "p2", "p1", "p2", "p3"],
        "seller_id": ["s1", "s2", "s1", "s3", "s2", "s1", "s2", "s3"],
        "price": [90.0, 40.0, 60.0, 70.0, 300.0, 20.0, 999.0, 25.0],
        "freight_value": [10.0, 10.0, 10.0, 10.0, 15.0, 5.0, 1.0, 5.0],
    })
    payments = pd.DataFrame({
        "order_id": ["oa1", "ob1", "ob2", "oc1", "oc2", "od1", "oe1", "oe2"],
        "payment_sequential": [1] * 8,
        "payment_type": ["credit_card", "boleto", "credit_card", "voucher",
                         "credit_card", "boleto", "credit_card", "debit_card"],
        "payment_installments": [1, 1, 3, 2, 10, 1, 1, 1],
        "payment_value": [100.0, 50.0, 70.0, 80.0, 315.0, 25.0, 1000.0, 30.0],
    })
    products = pd.DataFrame({
        "product_id": ["p1", "p2", "p3"],
        "product_category_name": ["cama_mesa_banho", "esporte_lazer", None],
    })
    translation = pd.DataFrame({
        "product_category_name": ["cama_mesa_banho", "esporte_lazer"],
        "product_category_name_english": ["bed_bath_table", "sports_leisure"],
    })
    return {
        "customers": customers,
        "orders": orders,
        "order_items": order_items,
        "payments": payments,
        "products": products,
        "category_translation": translation,
    }


@pytest.fixture
def raw_dir(tmp_path, raw_tables):
    """Write the synthetic tables to disk with the real Olist file names."""
    from src.config.config import RAW_FILES

    folder = tmp_path / "raw"
    folder.mkdir()
    for name, df in raw_tables.items():
        df.to_csv(folder / RAW_FILES[name], index=False)
    return folder
