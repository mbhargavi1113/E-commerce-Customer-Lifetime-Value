"""
E-commerce CLV — Central Configuration
=======================================
Single source of truth for:
  - Folder paths (data, artifacts, reports, logs)
  - Raw Olist file names and the columns each one must have
  - The target definition (history before the cut-off, value in the 12 months after)
  - Feature lists, split settings and hyperparameter grids

Every component, notebook and test imports from here instead of
hard-coding paths, column names or magic numbers.
"""

from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------
# Base directories
# ----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]  # project root

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
LOG_DIR = ROOT_DIR / "logs"

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, ARTIFACTS_DIR, LOG_DIR,
             FIGURES_DIR, METRICS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------
# Raw Olist files (Kaggle: olistbr/brazilian-ecommerce)
# ----------------------------------------------------------------
RAW_FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "products": "olist_products_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Columns the pipeline actually relies on (checked by data validation)
REQUIRED_COLUMNS = {
    "customers": ["customer_id", "customer_unique_id", "customer_state"],
    "orders": ["order_id", "customer_id", "order_status", "order_purchase_timestamp",
               "order_delivered_customer_date", "order_estimated_delivery_date"],
    "order_items": ["order_id", "order_item_id", "product_id", "seller_id",
                    "price", "freight_value"],
    "payments": ["order_id", "payment_sequential", "payment_type",
                 "payment_installments", "payment_value"],
    "products": ["product_id", "product_category_name"],
    "category_translation": ["product_category_name", "product_category_name_english"],
}

# Primary keys: duplicates on these would double-count revenue
PRIMARY_KEYS = {
    "customers": ["customer_id"],
    "orders": ["order_id"],
    "order_items": ["order_id", "order_item_id"],
    "payments": ["order_id", "payment_sequential"],
    "products": ["product_id"],
    "category_translation": ["product_category_name"],
}

# ----------------------------------------------------------------
# CLV target definition: purchase history BEFORE a cut-off -> value AFTER it
# ----------------------------------------------------------------
# Problem statement: "Predict the expected long-term value of a customer based
# on their purchase history and behavior."
#
#   history window : every purchase BEFORE the cut-off date  -> the features
#   future window  : the 12 months AFTER the cut-off date     -> the targets
#
# Features only ever use the history window, so the model never sees the
# future it is predicting (no data leakage).
ID_COL = "customer_unique_id"      # the real person (customer_id changes per order)
TIMESTAMP_COL = "order_purchase_timestamp"

# Olist effectively ends on 2018-08-31 (Sep/Oct 2018 hold only ~20 orders).
DATA_END_DATE = pd.Timestamp("2018-09-01")
FUTURE_WINDOW_MONTHS = 12
CUTOFF_DATE = DATA_END_DATE - pd.DateOffset(months=FUTURE_WINDOW_MONTHS)   # 2017-09-01

TARGET_COL = "will_buy_again"      # Yes/No: buys again in the next 12 months (the model's target)
VALUE_COL = "future_value_12m"     # money spent in the next 12 months (the long-term value)

# Orders that never produced revenue
EXCLUDED_STATUSES = ["canceled", "unavailable"]

# ----------------------------------------------------------------
# Features: purchase history and behaviour before the cut-off
# ----------------------------------------------------------------
NUMERIC_FEATURES = [
    "n_orders",            # how often they bought
    "recency_days",        # days since their last purchase
    "tenure_days",         # days since their first purchase
    "total_spend",         # total money spent so far
    "avg_order_value",     # average order value
    "max_order_value",     # biggest single order
    "total_items",         # items bought
    "n_categories",        # different product categories bought
    "avg_installments",    # average number of payment installments
    "freight_ratio",       # share of spend that went on delivery
    "avg_delivery_days",   # how long their deliveries took
    "late_delivery_share", # share of their orders that arrived late
]
CATEGORICAL_FEATURES = [
    "payment_type",        # payment method used most
    "customer_state",      # where they live
    "top_category",        # category they spent the most on
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ----------------------------------------------------------------
# Split, cross-validation and tuning
# ----------------------------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
SCORING = "roc_auc"     # the course's primary metric (accuracy misleads on rare Yes cases)

# Grids exactly as in the course (Unit 5)
PARAM_GRIDS = {
    "logistic_regression": {"C": [0.01, 0.1, 1, 10]},
    "random_forest": {"n_estimators": [100, 200], "max_depth": [5, 10, None]},
    "xgboost": {"max_depth": [3, 5, 7], "learning_rate": [0.01, 0.1, 0.3]},
}
