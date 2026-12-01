# Unit Progress Tracker — Ecommerce CLV Project

Every checkpoint from the PredictiveAnalysis (TransOrg) course units, with where it is covered.
The course examples use a churn (Yes/No) dataset. This project predicts a number (CLV), so where a step names churn columns or AUC, the equivalent used here is noted in *italics*.

## Unit 1 — Project Setup ✅

| Checkpoint | Where |
|---|---|
| Python 3.10+ | Python 3.13 (`setup.py` requires ≥ 3.10) |
| Virtual environment `venv/` (not committed) | `.gitignore` |
| `requirements.txt` with pandas, numpy, scikit-learn, matplotlib, seaborn, jupyter, flask | ✅ (+ xgboost, pytest) |
| Folder structure: `data/raw/`, `notebooks/01_eda.ipynb`, `src/__init__.py`, `src/logger.py`, `src/exception.py`, `src/components/{data_ingestion, data_transformation, model_trainer}.py`, `src/pipeline/{train_pipeline, predict_pipeline}.py`, `artifacts/`, `README.md`, `.gitignore` | ✅ all present |
| `.gitignore` has `venv/`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `artifacts/*.pkl`, `.env` | ✅ |
| README: what it predicts and why, dataset + source, setup/run steps, current status | ✅ `README.md` |
| GitHub repo, `main` branch, 2–3+ real commits | ✅ (initial commit, structure, EDA, README commits) |

## Unit 2 — Logging & Exception Handling ✅

| Checkpoint | Where |
|---|---|
| `src/logger.py` writes a new timestamped `.log` per run into `logs/` (course format, INFO level, creates `logs/`) | ✅ |
| `src/exception.py`: `error_message_detail()` + `CustomException` with file, line, message | ✅ |
| A component actually uses both | ✅ `load_raw_data()` and every class in `src/components/` |
| `logs/` in `.gitignore` | ✅ |
| Fresh log file appears after running ingestion | ✅ `python -m src.components.data_ingestion` |
| Feature branch `feature/logging-exception` pushed and merged via Pull Request | ✅ PR #1 |

## Unit 3 — EDA & Baseline ✅

| Checkpoint | Where |
|---|---|
| `notebooks/01_eda.ipynb` with exploration and plots | ✅ |
| `df.info()`, `df.describe()`, `df.shape` | ✅ `01_eda` Part 3 |
| Target balance with `value_counts(normalize=True)` | ✅ *repeat buyers 4.6% vs one-time 95.4%* |
| Missing values sorted, descending | ✅ |
| Type conversion with `errors='coerce'` and nulls counted | ✅ *purchase timestamp (text → datetime), 0 nulls* |
| Plot 1: target distribution | ✅ *"Repeat Buyer Distribution"* |
| Plot 2: target by a category, `hue`, x-tick rotation 15 | ✅ *"Repeat Buyers by Payment Type"* |
| Plot 3: correlation heatmap, `annot=True`, `cmap='coolwarm'` | ✅ |
| 2–3 written observations | ✅ |
| Rough baseline: LabelEncoder loop, drop target + ID, 80/20, `random_state=42`, stratified | ✅ `04_baseline_model` |
| Baseline accuracy and AUC recorded | ✅ *LogisticRegression on "buys again?": accuracy 0.954, AUC 0.577*; *regression baseline R² 0.939* |
| Data Story answering the 4 questions | ✅ end of `04_baseline_model` |
| Extra depth | `02_customer_behaviour`, `03_clv_target_generation` (leakage fix) |

## Unit 4 — Data Pipeline ✅

| Checkpoint | Where |
|---|---|
| `DataIngestion` with `__init__` and `initiate_data_ingestion()` | ✅ `src/components/data_ingestion.py` |
| Type conversion inside ingestion | ✅ *timestamps via `pd.to_datetime(errors="coerce")`* |
| Split `test_size=0.2`, `random_state=42`, stratified | ✅ *stratified on repeat buyers* |
| `artifacts/raw.csv`, `train.csv`, `test.csv` | ✅ |
| `DataTransformation` with `get_data_transformer(numeric_cols, categorical_cols)` and `initiate_data_transformation(train_path, test_path)` | ✅ |
| Numeric: median imputer + StandardScaler. Categorical: most-frequent imputer + OneHotEncoder(handle_unknown="ignore"). Steps named `"num"` / `"cat"` | ✅ |
| `fit_transform` on train, `transform` only on test | ✅ (also tested in `tests/`) |
| `artifacts/preprocessor.pkl` saved with pickle | ✅ |
| Print "Transformed training shape:" / "Transformed test shape:" | ✅ `05_data_pipeline`, `train_pipeline.py` |
| Reload `preprocessor.pkl` with pickle and print its type | ✅ `05_data_pipeline` |
| Buddy-pair review: partner runs the pipeline on their machine | ⏳ to do in class (README has the steps) |

> Column lists come from `src/config/config.py` instead of `select_dtypes(object)`, because pandas 3 reads text as `str`, which `object` misses.

## Unit 5 — Model Training & Tuning ✅

| Checkpoint | Where |
|---|---|
| Three candidates: linear, Random Forest, XGBoost | ✅ *Ridge / RandomForestRegressor / XGBRegressor* |
| 5-fold CV on train; print + log each mean score | ✅ *scoring R² instead of ROC AUC* |
| Tune only the best (`max(scores, key=scores.get)`) with GridSearchCV, `cv=5`, `n_jobs=-1` | ✅ |
| Print `best_params_` and `best_score_` | ✅ |
| Test set used once, after tuning | ✅ |
| `artifacts/model.pkl` | ✅ |
| Comparison table: model, CV before tuning, test after tuning, "selected" marker | ✅ README + `reports/metrics/model_comparison.csv` |
| Note on test vs CV gap | ✅ CV 0.948 vs test 0.938 |
| One-line justification | ✅ README |
| Extra | naive-rule comparison, repeat-buyer AUC 0.554, top-10% capture |

## Topic requirement — long-term value from purchase history ✅

The topic asks for "the expected long-term value of a customer based on their purchase history and behavior".

| Item | Where |
|---|---|
| Purchase-history summary (frequency, recency, T, monetary value) | `src/components/history_clv.py` |
| BG/NBD (future purchases, P(alive)) + Gamma-Gamma (value per purchase) | `src/components/history_clv.py` |
| Checked against the published CDNOW parameters | `tests/test_history_clv.py` |
| Holdout validation on 6 unseen months | `notebooks/07_lifetime_value_history.ipynb` |
| 12 / 24 / 36-month value per customer | `artifacts/history_clv_predictions.csv` |
| Comparison with Approach A | notebook 07, README |
| Runs in the training pipeline | `src/pipeline/train_pipeline.py` |

## Unit 6 — Deployment ⏳ (next)
- [ ] `src/pipeline/predict_pipeline.py`: load `preprocessor.pkl` + `model.pkl`, predict CLV from first-order details
- [ ] Flask app with an input form
- [ ] Deploy (e.g. Render)
