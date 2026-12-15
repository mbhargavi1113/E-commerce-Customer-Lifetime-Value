# Ecommerce CLV Project
### E-commerce Customer Lifetime Value Prediction

> **Problem statement:** predict the expected long-term value of a customer based on their purchase history and behaviour.

For every customer, the project looks at their **purchase history and behaviour up to a cut-off date** and predicts what they will do in the **next 12 months**: whether they buy again, and how much they are expected to spend.

**🌐 Live app:** https://e-commerce-customer-lifetime-value.onrender.com/

**Summary:** Using 2 years of Olist (Brazil) e-commerce orders, each customer's purchase history before 1 Sep 2017 is turned into 15 features, and the next 12 months show whether they bought again. Because 97.5% of customers never return, predicting money directly fails (R² ≤ 0), so a Logistic Regression model predicts the *chance of buying again* (test AUC 0.59; its top 10% holds 1.9× more returning customers than a random 10%), and the expected long-term value = chance × BRL 167.44, the average 12-month spend of a returning customer. The Flask web app takes a customer's purchase history and shows their chance of returning and expected value.

---

## Overview

Online stores spend money to win every customer, but most never come back. Knowing each customer's expected future value lets a business:

- find the customers most likely to return and target them first
- decide how much to spend on keeping each customer
- forecast next year's revenue from the existing customer base

The project follows the PredictiveAnalysis (TransOrg) course units: environment setup → logging & exceptions → EDA & baseline → data pipeline → model training → prediction pipeline & deployment.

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

## Problem Definition

```
|-------- history window --------|-------- future window: 12 months --------|
first order                  CUT-OFF                                      data end
                           1 Sep 2017                                    1 Sep 2018
        features come from here         targets come from here
```

| | |
|---|---|
| **Customers** | 22,226: everyone who bought at least once before the cut-off |
| **Features (15)** | purchase history and behaviour before the cut-off: number of orders, recency, tenure, total / average / biggest spend, items, categories, installments, freight share, delivery time, late-delivery share, main payment type, state, top category |
| **Model target** | `will_buy_again`: 1 if the customer buys again in the next 12 months (2.5% do) |
| **Value target** | `future_value_12m`: money spent in the next 12 months |
| **Expected long-term value** | P(buy again) × average 12-month spend of a returning customer (BRL 167) |
| **Main metric** | ROC AUC, as in the course: accuracy is misleading because 97.5% never return |

### Avoiding data leakage
An earlier version used `CLV = total_spending` with features such as `total_product_price + total_freight` and `total_orders × average_order_value`. These add up to the target itself (correlation = 1.0), so the model was copying the answer. The cut-off design fixes it:

- features use **only** what happened before the cut-off (delivery facts only if the parcel arrived before it)
- targets use **only** the 12 months after it
- the preprocessor is fitted on the **train split only**, and the test split is used **once**

A unit test adds a future order to a customer and checks that only the targets change (`tests/test_feature_engineering.py`).

---

## Project Structure

```text
Ecommerce_clv_project/
├── data/raw/                     # Olist CSVs (download from Kaggle, not committed)
├── notebooks/
│   ├── 01_eda.ipynb              # Unit 3 checkpoint: data understanding, EDA, required plots
│   ├── 02_customer_behaviour.ipynb   # who comes back, how fast, after which purchases
│   ├── 03_clv_target_generation.ipynb # leakage demo, cut-off design, targets & features
│   ├── 04_baseline_model.ipynb   # LabelEncoder + LogisticRegression baseline (accuracy, AUC), Data Story
│   ├── 05_data_pipeline.ipynb    # Unit 4: DataIngestion + DataTransformation
│   └── 06_model_training.ipynb   # Unit 5: CV comparison, tuning, evaluation, expected value
├── src/
│   ├── config/config.py          # paths, columns, cut-off date, features, grids
│   ├── entity/config_entity.py   # dataclasses for each pipeline stage
│   ├── components/
│   │   ├── data_ingestion.py     # load raw → validate → customer table → split
│   │   ├── data_validation.py    # schema, duplicates, dates, value checks → JSON
│   │   ├── feature_engineering.py# order table, history features, future targets
│   │   ├── data_transformation.py# ColumnTransformer → preprocessor.pkl
│   │   ├── model_evaluation.py   # AUC, lift, expected value, money metrics
│   │   └── model_trainer.py      # compare, tune, test once → model.pkl
│   ├── pipeline/
│   │   ├── train_pipeline.py     # runs everything end to end
│   │   └── predict_pipeline.py   # Unit 6: CustomData + PredictPipeline
│   ├── logger.py                 # timestamped log file per run
│   ├── exception.py              # CustomException with file + line
│   └── utils.py                  # save/load objects and JSON
├── artifacts/                    # raw.csv, train.csv, test.csv, preprocessor.pkl, model.pkl,
│                                 # prediction_config.json (numbers + dropdown options for the app)
├── templates/index.html          # Unit 6: the web form and result
├── app.py                        # Unit 6: Flask app (/ , /predict, /api/predict, /health)
├── reports/figures/              # every chart from the notebooks
├── reports/metrics/              # validation report, model comparison, metrics
├── tests/                        # 24 pytest tests on synthetic data (no download needed)
├── logs/
├── .github/workflows/tests.yml   # runs the tests on every push
├── UNIT_PROGRESS.md              # course checkpoint checklist
└── requirements.txt · .python-version · setup.py · pytest.ini · .gitignore · README.md
```

---

## Pipeline Architecture

```
 data/raw/*.csv
      │
      ▼
 DataValidation ──────────────► reports/metrics/data_validation_report.json
      │
      ▼
 Feature engineering  (history before the cut-off + targets in the 12 months after)
      │
      ▼
 DataIngestion ───────────────► artifacts/raw.csv, train.csv, test.csv  (80/20, stratified)
      │
      ▼
 DataTransformation ──────────► artifacts/preprocessor.pkl
      │
      ▼
 ModelTrainer  (CV AUC → tune best → test once)
      │
      ├──────────────────────► artifacts/model.pkl
      └──────────────────────► reports/metrics/model_comparison.csv, final_metrics.json
      │
      ▼
 Expected value = P(buy again) × BRL 167 ──► reports/metrics/expected_value_metrics.json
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

# 4. Train (about 1 minute)
python -m src.pipeline.train_pipeline

# 5. Tests (no data download needed)
pytest

# 6. Web app (Unit 6)
python app.py                      # then open http://localhost:5000
```

---

## Web App & Deployment (Unit 6)

```
 form (purchase history) ─► CustomData ─► 1-row DataFrame with the 15 features
                                              │
                    preprocessor.pkl ─► transform()   (never fit on new customers)
                                              │
                           model.pkl ─► chance of buying again in the next 12 months
                                              │
                                              ▼
              expected 12-month value = chance × BRL 167.44
```

- **`CustomData`** turns simple inputs (orders, money spent, days since last order, …) into the exact 15 model columns, calculating `avg_order_value`, `freight_ratio` and `late_delivery_share` the same way as in training. It rejects missing, non-numeric, out-of-range and impossible values (e.g. biggest order larger than total spend) with a clear message instead of crashing.
- **`PredictPipeline`** loads `preprocessor.pkl`, `model.pkl` and `prediction_config.json` once and uses `transform()`, so new customers never change the learned rules.
- **Result page:** a plain-English verdict ("Likely / Unlikely to buy again") with the probability to one decimal, the expected value, the chance of buying again, and how it compares with an average customer (2.5%).
- **JSON API:** `POST /api/predict` with the same fields returns the prediction as JSON.

**Deployed on Render** (free web service):

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `gunicorn app:app` |
| Python version | `3.11.9` (from `.python-version`) |

`gunicorn` is a production server; `python app.py` runs Flask's development server, which is only for local testing. `model.pkl` and `preprocessor.pkl` are committed so the server can load them, and `pandas`, `numpy` and `scikit-learn` are pinned to the versions that trained them.

---

## Key Findings (EDA)

- **97% of customers buy only once.** Getting customers back is the business problem.
- **Only 2.5% of customers buy again** in the 12 months after the cut-off.
- **Past behaviour matters:** 3+ past orders → 19% return, against 2.4% with one order. Recent buyers return more (3.2% vs 1.9%).
- **A late delivery halves the return rate** (1.2% vs 2.6%). Voucher payers return more (3.4%) than boleto payers (2.1%).
- **Every single behaviour is only weakly linked** to returning (all correlations < 0.07), so individual predictions are hard.

---

## Results

### Baseline (Unit 3)

LabelEncoder + `LogisticRegression(max_iter=1000)`, 80/20 split, `random_state=42`, `stratify=y`:

| | Accuracy | AUC |
|---|---|---|
| Say "nobody comes back" | 0.975 | 0.50 |
| Baseline LogisticRegression | 0.974 | 0.598 |

Accuracy is no better than "nobody comes back"; AUC shows a weak but real signal.

### Choosing models that suit the problem (Unit 5, step 0)

The value is an amount of money, so regression models were tried first, predicting `future_value_12m` directly (5-fold CV on the training set):

| Regression model | CV R² |
|---|---|
| LinearRegression | −0.008 |
| RandomForestRegressor | −0.167 |
| XGBRegressor | −0.259 |

All three fail (R² ≤ 0 = no better than predicting the average), because 97.5% of customers spend nothing after the cut-off. So the problem is split in two: **will the customer come back?** (classification, where history does carry signal), then **× the average spend of a returning customer**. The classifiers compared below suit a rare Yes/No outcome.

### Model comparison (Unit 5)

Three standard classifiers for a rare Yes/No outcome, 5-fold CV on the training set, scored by ROC AUC, tuned with the course's grids:

| Model | CV AUC (before tuning) | Test AUC (after tuning) | Selected |
|---|---|---|---|
| **LogisticRegression** | 0.5884 | **0.5905** | ✅ |
| RandomForest | 0.5266 | – | |
| XGBoost | 0.5330 | – | |

- **Tuned:** `C = 0.01`, CV AUC 0.5972. **Test AUC 0.5905 is close to the CV score**, so there is no sign of overfitting.
- **Why LogisticRegression:** with only 2.5% returning customers and weak signals, the simple model generalises best; the tree models overfit noise.
- **Classification report:** at the default 0.5 cut every customer is predicted "No" (no one's chance reaches 50%), so the probabilities are used for ranking and value instead.
- **Ranking:** the top 10% of customers by predicted chance contain **1.9×** as many returning customers as a random 10%, and 24% of the test customers' future revenue.

### Expected long-term value

Expected value = P(buy again) × BRL 167.44 (the average 12-month spend of returning customers in the training set).

| On the 4,446 test customers | Value |
|---|---|
| Predicted 12-month revenue (sum of expected values) | BRL 18,852 |
| Actual 12-month revenue | BRL 19,514 (within 3.4%) |
| Per-customer R² / RMSE / MAE | 0.007 / 36.23 / 8.37 |

Predicting the money amount directly with regression gives R² ≈ 0 (−0.006), which is why the value is built from the probability.

### Honest conclusion
Purchase history gives a **real but weak** signal about who will return (AUC 0.59, lift 1.9×). The model is reliable for **totals**, such as forecasting revenue and setting retention budgets, but individual values are rough. With ~97% one-time buyers, the next real improvement would come from richer data (reviews, browsing, marketing contact), not from heavier models.

---

## Course Roadmap

| Unit | Topic | Status |
|---|---|---|
| 1 | Environment, structure, Git | ✅ |
| 2 | Logging & custom exceptions | ✅ |
| 3 | EDA, baseline, Data Story | ✅ notebooks 01–04 |
| 4 | Data pipeline (ingestion, transformation) | ✅ notebook 05 |
| 5 | Model training & tuning | ✅ notebook 06 |
| 6 | Prediction pipeline & Flask deployment | ✅ `app.py`, live on Render |

Detailed checklist: [UNIT_PROGRESS.md](UNIT_PROGRESS.md)

---

## Tools
Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Seaborn · Jupyter · pytest · Git/GitHub · Flask · gunicorn · Render

## Author
**Bhargavi** — PredictiveAnalysis (TransOrg) course project
