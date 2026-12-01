# Ecommerce CLV Project
### E-commerce Customer Lifetime Value (CLV) Prediction

> **Topic:** predict the expected long-term value of a customer based on their purchase history and behaviour.

The project answers this in two complementary ways:

| | Approach A — first order | Approach B — purchase history |
|---|---|---|
| **Question** | What will a **new** customer be worth in their first year? | What is **every** customer expected to be worth over the next **1, 2 and 3 years**? |
| **Inputs** | Only the first order | Whole purchase history: how often, how recently, how much |
| **Method** | Supervised regression (Ridge vs Random Forest vs XGBoost) | Probabilistic BG/NBD + Gamma-Gamma models |
| **Notebooks** | 03–06 | 07 |

> True lifetime can't be observed (customers are still alive), so, as in industry, value is predicted over fixed horizons. Olist covers only two years, so the longest horizon that can be checked against real data is 12 months; Approach B projects forward to 36 months.

---

## Overview

Online stores spend money to win every new customer, but they don't know which ones will become valuable. A **Customer Lifetime Value (CLV)** prediction made at the first order lets a business:

- spot high-value customers early (VIP onboarding, priority support)
- decide how much to spend on retaining each customer
- forecast revenue from new customers and from the existing customer base

This project builds an end-to-end, reproducible machine-learning pipeline for CLV on real Brazilian e-commerce data. It follows the PredictiveAnalysis (TransOrg) course units: environment setup → logging & exceptions → EDA → data pipeline → model training.

---

## Dataset — Olist Brazilian E-Commerce

| | |
|---|---|
| **Source** | [Kaggle: olistbr/brazilian-ecommerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) |
| **Period** | Sep 2016 – Aug 2018 |
| **Size** | ~99k orders, ~96k unique customers, ~113k order items |
| **Tables used** | customers, orders, order_items, order_payments, products, category name translation |

```
customers ──customer_id──► orders ──order_id──► order_items ──product_id──► products ──► category_translation
                                   └─order_id──► payments
```

> ⚠️ `customer_id` is a **new id for every order**. The real person is `customer_unique_id`. Grouping by `customer_id` would make every customer look like a one-time buyer.

---

## Problem Definition — Approach A (first order)

| | |
|---|---|
| **Task** | Regression |
| **Target** | `clv_12m`: total amount paid in the **365 days starting at the first order** |
| **Unit** | one row per `customer_unique_id` |
| **Features** | first-order value, items, sellers, freight, freight share, highest item price, installments, purchase month/day/hour, weekend flag, payment type, state, product category |
| **Population** | customers whose first order is before **2017-09-01**, so the whole 12-month window is inside the data |
| **Metrics** | R² (CV & tuning), RMSE, MAE, **top-10% capture** (share of the truly most valuable 10% that the model also ranks in its top 10%) |
| **Benchmark** | naive rule **CLV = first order value** |

### Avoiding data leakage
An earlier version used `CLV = total_spending` with features such as `total_product_price + total_freight` and `total_orders × average_order_value`. These add up to the target itself (correlation = 1.0), so the model was copying the answer. The current design:

- builds features **only from the first order** (`drop_duplicates(keep="first")`, never `groupby().first()`, which can borrow values from later orders)
- puts later orders **only** in the target
- fits the preprocessor on the **train split only**
- uses the test split **once**

The leakage rules are covered by unit tests (`tests/test_feature_engineering.py`).

## Problem Definition — Approach B (purchase history)

| | |
|---|---|
| **Unit of time** | weeks. A *purchase* = all orders a customer placed on one day |
| **Inputs per customer** | `frequency` (repeat purchases), `recency` (weeks from first to last purchase), `T` (weeks since first purchase), `monetary_value` (average repeat spend) |
| **BG/NBD** | expected number of future purchases and P(alive), the chance the customer hasn't silently left |
| **Gamma-Gamma** | expected value of each future purchase |
| **Output** | expected discounted value over the next 12 / 24 / 36 months (1% monthly discount) |
| **Validation** | fit on data before 2018-03-01, predict the next 6 months, compare with what actually happened |
| **Implementation** | written with scipy in `src/components/history_clv.py` (the `lifetimes` library fails on pandas 3). Tests reproduce the parameters published in the original papers on the CDNOW dataset |

---

## Project Structure

```text
Ecommerce_clv_project/
├── data/
│   ├── raw/                          # Olist CSVs (download from Kaggle, not committed)
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb                  # Unit 3 checkpoint: data understanding, EDA, required plots
│   ├── 02_customer_behaviour.ipynb   # repeat buying, time to 2nd order, segments
│   ├── 03_clv_target_generation.ipynb# leakage demo, clv_12m definition & checks
│   ├── 04_baseline_model.ipynb       # naive rule, rough baseline (R², accuracy, AUC), Data Story
│   ├── 05_data_pipeline.ipynb        # Unit 4: DataIngestion + DataTransformation
│   ├── 06_model_training.ipynb       # Unit 5: CV comparison, tuning, evaluation
│   └── 07_lifetime_value_history.ipynb # Approach B: long-term value from purchase history
├── src/
│   ├── config/config.py              # paths, columns, target window, features, grids
│   ├── entity/config_entity.py       # dataclasses for each pipeline stage
│   ├── components/
│   │   ├── data_ingestion.py         # load raw → validate → customer table → split
│   │   ├── data_validation.py        # schema, duplicates, dates, value checks → JSON
│   │   ├── feature_engineering.py    # order table, first-order features, clv_12m
│   │   ├── data_transformation.py    # ColumnTransformer → preprocessor.pkl
│   │   ├── model_evaluation.py       # R², RMSE, MAE, top-10% capture, naive rule
│   │   ├── model_trainer.py          # compare, tune, test once → model.pkl
│   │   └── history_clv.py            # Approach B: RFM summary, BG/NBD, Gamma-Gamma, 12/24/36-month CLV
│   ├── pipeline/
│   │   ├── train_pipeline.py         # runs everything end to end
│   │   └── predict_pipeline.py       # Unit 6 (placeholder)
│   ├── logger.py                     # timestamped log file per run
│   ├── exception.py                  # CustomException with file + line
│   └── utils.py                      # save/load objects and JSON
├── artifacts/                        # raw.csv, train.csv, test.csv, preprocessor.pkl, model.pkl
├── reports/
│   ├── figures/                      # every chart from the notebooks
│   └── metrics/                      # validation report, baseline & model metrics
├── tests/                            # 25 pytest tests on synthetic + CDNOW reference data (no download needed)
├── logs/
├── .github/workflows/tests.yml       # runs the tests on every push
├── UNIT_PROGRESS.md                  # course unit checklist
├── requirements.txt · setup.py · pytest.ini · .gitignore
└── README.md
```

### Directory responsibilities

| Module | Responsibility |
|---|---|
| `config/config.py` | The only place paths, column names, the CLV window, feature lists and hyperparameter grids are defined |
| `data_validation.py` | Stops on missing columns. Records duplicates, bad dates, negative values and orphan orders in `reports/metrics/data_validation_report.json` |
| `feature_engineering.py` | Converts dates, drops canceled orders, builds one row per order, then one row per customer from the first order, plus the 12-month target |
| `data_ingestion.py` | Orchestrates load → validate → build → `check_target()` → stratified 80/20 split (stratified on repeat buyers) |
| `data_transformation.py` | Median impute + scale numeric columns; most-frequent impute + one-hot categorical columns; unknown categories ignored |
| `model_trainer.py` | 5-fold CV on Ridge, Random Forest and XGBoost → GridSearchCV on the best → single test evaluation → save |
| `history_clv.py` | Approach B: purchase-history summary → 6-month holdout check → BG/NBD + Gamma-Gamma on all data → `history_clv_predictions.csv` (P(alive), expected purchases, 12/24/36-month value per customer) |

---

## Pipeline Architecture

```
 data/raw/*.csv
      │
      ▼
 DataValidation ──────────────► reports/metrics/data_validation_report.json
      │
      ▼
 Feature engineering  (first-order features + clv_12m)
      │
      ▼
 DataIngestion ───────────────► artifacts/raw.csv, train.csv, test.csv
      │
      ▼
 DataTransformation ──────────► artifacts/preprocessor.pkl
      │
      ▼
 ModelTrainer  (CV → tune → test once)
      │
      ├──────────────────────► artifacts/model.pkl
      └──────────────────────► reports/metrics/model_comparison.csv, final_metrics.json

 Approach B (same order table)
      │
      ▼
 Purchase-history summary (frequency, recency, T, monetary value)
      │
      ▼
 HistoryCLVTrainer (holdout check → BG/NBD + Gamma-Gamma)
      │
      ├──────────────────────► artifacts/history_clv_model.pkl, history_clv_predictions.csv
      └──────────────────────► reports/metrics/history_clv_metrics.json
```

---

## Setup & How to Run

```bash
# 1. Virtual environment
python -m venv venv
venv\Scripts\activate              # Windows
# source venv/bin/activate         # macOS / Linux

# 2. Install
pip install -r requirements.txt

# 3. Data: download the Olist dataset from Kaggle and copy these files into data/raw/
#    olist_customers_dataset.csv          olist_orders_dataset.csv
#    olist_order_items_dataset.csv        olist_order_payments_dataset.csv
#    olist_products_dataset.csv           product_category_name_translation.csv

# 4. Train both approaches (≈ 3–4 minutes)
python -m src.pipeline.train_pipeline

# 5. Tests (no data download needed)
pytest
```

Run each stage on its own: `python -m src.components.data_ingestion`. To follow the analysis, run the notebooks in order, 01 → 06.

---

## Key Findings (EDA)

- **97% of customers buy only once.** Retention, not order size, is the weak point.
- **97% of repeat purchases happen within a year** of the first, which justifies the 12-month window. 31% of "second orders" are on the same day (the customer checked out twice).
- **The first category matters:** home appliances (≈ 9%), fashion bags (≈ 6%) and furniture/decor (≈ 4.5%) bring customers back more than telephony or housewares (≈ 2.5%).
- **A big first order does not mean a loyal customer:** the repeat rate is 2.6–3.3% in every value band.
- **Value is concentrated:** the top 10% of customers bring ~39% of 12-month revenue.

---

## Results

### Baseline (Unit 3)

| Model | Test R² | RMSE | MAE |
|---|---|---|---|
| Naive rule (CLV = first order) | 0.9374 | 55.59 | 7.74 |
| Rough LinearRegression (label-encoded) | 0.9386 | 55.09 | 14.48 |

Seen as a Yes/No question ("will the customer buy again within 12 months?"), a rough `LogisticRegression(max_iter=1000)` gets **accuracy 0.954 and AUC 0.577**. The accuracy is the same as saying "nobody comes back", which is why accuracy is not trusted here.

### Model comparison (Unit 5)

5-fold CV on the training split, scored by R². Only the best model was tuned.

| Model | CV R² (default) | CV R² (tuned) | Test R² | Selected |
|---|---|---|---|---|
| **Linear Regression (Ridge)** | 0.9478 | 0.9481 | **0.9383** | ✅ |
| Random Forest | 0.9366 | – | – | |
| XGBoost | 0.8949 | – | – | |

- **Best params:** `alpha = 10`. **CV-test gap:** 0.01, so no overfitting.
- **Why Ridge:** CLV is almost linear in first-order value. The tree models chase a few very large customers.
- **Versus the naive rule:** slightly better R²/RMSE, and better on **repeat buyers** (MAE 161.5 vs 169.5). But it is worse on one-time buyers (MAE 7.6 vs 0), and has the same top-10% capture (0.885).
- **Spotting repeat buyers:** ranking customers by predicted extra spend gives AUC 0.554, only slightly better than chance.

### Approach B — long-term value from purchase history

**Validation on 6 unseen months (Mar–Aug 2018):**

| | Predicted | Actual |
|---|---|---|
| Repeat purchases | 739 | 721 (within 3%) |
| Revenue from them | R$ 114,451 | R$ 107,066 (within 7%) |

- **Shop-level forecasts are accurate.** Average predicted purchases also match actual ones for each group of customers (0, 1, 2, 3+ past repeat purchases).
- **Individual customers are hard:** AUC 0.59 for "will buy again". Per-customer spend errors are no better than predicting 0.
- **Fitted on all data:** a typical customer makes 0.032 repeat purchases a year (about 1 in 31 buys again), worth ≈ R$159 each. About 85% of customers stop after any given purchase.

| Horizon | Average expected future value per customer | Total for all 94,990 customers |
|---|---|---|
| next 12 months | R$ 2.44 | R$ 232,247 |
| next 24 months | R$ 3.58 | R$ 339,624 |
| next 36 months | R$ 4.27 | R$ 405,497 |

Customers with 3+ repeat purchases are worth ≈ R$168 over 36 months, against ≈ R$4 for one-time buyers. The top 10% hold 21% of the expected future value.

### Honest conclusion
- **Approach A** scores new customers on day one but mostly learns "CLV ≈ first order".
- **Approach B** gives reliable long-term totals and a ranked list of existing customers, but individual predictions stay uncertain.
- Both point to the same limit: with ~97% one-time buyers, Olist holds little signal about **who** will return. The next real improvement would come from **new signals** (review scores, delivery delays, browsing or marketing data), not from heavier models.

---

## Course Roadmap

| Unit | Topic | Status |
|---|---|---|
| 1 | Environment, structure, Git | ✅ |
| 2 | Logging & custom exceptions | ✅ |
| 3 | EDA, baseline, Data Story | ✅ notebooks 01–04 |
| 4 | Data pipeline (ingestion, transformation) | ✅ notebook 05 |
| 5 | Model training & tuning | ✅ notebook 06 |
| + | Long-term value from purchase history (topic requirement) | ✅ notebook 07 |
| 6 | Prediction pipeline & Flask deployment | ⏳ |

Detailed checklist: [UNIT_PROGRESS.md](UNIT_PROGRESS.md)

---

## Tools
Python · pandas · NumPy · SciPy · scikit-learn · XGBoost · Matplotlib · Seaborn · Jupyter · pytest · Git/GitHub · Flask (Unit 6)

## Author
**Bhargavi** — PredictiveAnalysis (TransOrg) course project
