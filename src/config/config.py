"""
E-commerce CLV — Central Configuration
=======================================
Single source of truth for:
  - Folder paths (data, artifacts, reports, logs)
  - Raw Olist file names and the columns each one must have
  - The CLV target definition (12-month window)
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
    "orders": ["order_id", "customer_id", "order_status", "order_purchase_timestamp"],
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
# CLV target definition
# ----------------------------------------------------------------
# clv_12m = total amount a customer pays in the 365 days starting at
# their FIRST order. Features describe ONLY that first order, so the
# model never sees information from the future it is predicting.
ID_COL = "customer_unique_id"      # the real person (customer_id changes per order)
TARGET_COL = "clv_12m"
TIMESTAMP_COL = "order_purchase_timestamp"

CLV_WINDOW_DAYS = 365
# Olist effectively ends on 2018-08-31 (Sep/Oct 2018 hold only ~20 orders).
DATA_END_DATE = pd.Timestamp("2018-09-01")
# Only customers whose 12-month window fits completely inside the data are used.
FIRST_ORDER_CUTOFF = DATA_END_DATE - pd.Timedelta(days=CLV_WINDOW_DAYS)

# Orders that never produced revenue
EXCLUDED_STATUSES = ["canceled", "unavailable"]

# A customer is a "repeat buyer" if 12-month spend exceeds the first order by more than this
REPEAT_TOLERANCE = 0.01

# ----------------------------------------------------------------
# Features (all known on the day of the first order)
# ----------------------------------------------------------------
NUMERIC_FEATURES = [
    "first_order_value",
    "n_items",
    "n_sellers",
    "freight_value",
    "freight_ratio",
    "max_item_price",
    "payment_installments",
    "purchase_month",
    "purchase_dayofweek",
    "purchase_hour",
    "is_weekend",
]
CATEGORICAL_FEATURES = [
    "payment_type",
    "customer_state",
    "product_category",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ----------------------------------------------------------------
# Approach B: lifetime value from purchase history (BG/NBD + Gamma-Gamma)
# ----------------------------------------------------------------
# Uses each customer's whole purchase history (how often, how recently,
# how much) to estimate the expected value over the next 1-3 years.
HISTORY_TIME_UNIT_DAYS = 7                       # model time is measured in weeks
WEEKS_PER_MONTH = 365.25 / 12 / 7                # ~4.35
HISTORY_CALIBRATION_END = pd.Timestamp("2018-03-01")   # validation: fit before this date...
HISTORY_OBSERVATION_END = DATA_END_DATE                # ...and check the 6 months after it
CLV_HORIZONS_MONTHS = [12, 24, 36]
MONTHLY_DISCOUNT_RATE = 0.01                     # ~12.7% a year: money later is worth less today
# Most Olist repeat buyers have only ONE repeat purchase, so the spend model's
# parameters can run off to extreme values. A tiny penalty keeps them stable.
GAMMA_GAMMA_PENALIZER = 1e-5

# ----------------------------------------------------------------
# Split, cross-validation and tuning
# ----------------------------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
SCORING = "r2"          # higher is better (the regression stand-in for AUC)

PARAM_GRIDS = {
    "linear_regression": {"alpha": [0.01, 0.1, 1, 10, 100]},
    "random_forest": {"n_estimators": [100, 200], "max_depth": [5, 10, None]},
    "xgboost": {"max_depth": [3, 5, 7], "learning_rate": [0.01, 0.1, 0.3]},
}
