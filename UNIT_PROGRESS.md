# Unit Progress Tracker — Ecommerce CLV Project

Every checkpoint from the PredictiveAnalysis (TransOrg) course units, with where it is covered.
The course example predicts churn (Yes/No). This project predicts whether a customer buys again (Yes/No) from their purchase history, then turns that into expected long-term value, so the course steps apply directly; where a step names churn columns, the equivalent used here is noted in *italics*.

## Unit 1 — Project Setup ✅

| Checkpoint | Where |
|---|---|
| Python 3.10+ | Python 3.11.9 (`.python-version`; `setup.py` requires ≥ 3.10) |
| Virtual environment `venv/` (not committed) | `.gitignore` |
| `requirements.txt` with pandas, numpy, scikit-learn, matplotlib, seaborn, jupyter, flask | ✅ (+ xgboost, pytest) |
| Folder structure: `data/raw/`, `notebooks/01_eda.ipynb`, `src/__init__.py`, `src/logger.py`, `src/exception.py`, `src/components/{data_ingestion, data_transformation, model_trainer}.py`, `src/pipeline/{train_pipeline, predict_pipeline}.py`, `artifacts/`, `README.md`, `.gitignore` | ✅ all present |
| `.gitignore` has `venv/`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `.env` | ✅ (`artifacts/*.pkl` removed in Unit 6: the deployed app needs them) |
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
| Target balance with `value_counts(normalize=True)` | ✅ *will_buy_again: 2.5% yes vs 97.5% no* |
| Missing values sorted, descending | ✅ |
| Type conversion with `errors='coerce'` and nulls counted | ✅ *purchase timestamp (text → datetime), 0 nulls* |
| Plot 1: target distribution | ✅ *"Will Buy Again Distribution"* |
| Plot 2: target by a category, `hue`, x-tick rotation 15 | ✅ *"Will Buy Again by Payment Type"* |
| Plot 3: correlation heatmap, `annot=True`, `cmap='coolwarm'` | ✅ |
| 2–3 written observations | ✅ |
| Baseline: LabelEncoder loop, drop target + ID, 80/20, `random_state=42`, `stratify=y`, `LogisticRegression(max_iter=1000)` | ✅ `04_baseline_model` |
| Baseline accuracy and AUC recorded | ✅ *accuracy 0.974, AUC 0.598* |
| Data Story answering the 4 questions | ✅ end of `04_baseline_model` |
| Extra depth | `02_customer_behaviour`, `03_clv_target_generation` (cut-off design, leakage fix) |

## Unit 4 — Data Pipeline ✅

| Checkpoint | Where |
|---|---|
| `DataIngestion` with `__init__` and `initiate_data_ingestion()` | ✅ `src/components/data_ingestion.py` |
| Type conversion inside ingestion | ✅ *timestamps via `pd.to_datetime(errors="coerce")`* |
| Split `test_size=0.2`, `random_state=42`, `stratify` on the target | ✅ `stratify=df["will_buy_again"]` |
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
| Models chosen to suit the problem | ✅ regression models tried first and failed (R² ≤ 0); two-step chosen: classifiers for "will buy again" × average spend (notebook 06, step 0) |
| Shortlist of three: `LogisticRegression(max_iter=1000)`, `RandomForestClassifier(random_state=42)`, `XGBClassifier(eval_metric="logloss", random_state=42)` | ✅ `src/components/model_trainer.py` |
| 5-fold CV on train, `scoring="roc_auc"`; print + log each mean CV AUC | ✅ |
| Tune only the best (`max(scores, key=scores.get)`) with GridSearchCV, `cv=5`, `scoring="roc_auc"`, `n_jobs=-1`, course grids | ✅ |
| Print `best_params_` and `best_score_` | ✅ |
| Test set used once: `roc_auc_score` + `classification_report` | ✅ |
| `artifacts/model.pkl` (`os.makedirs("artifacts", exist_ok=True)`) | ✅ |
| Comparison table: Model, CV AUC (before tuning), Test AUC (after tuning), selected marker | ✅ README + `reports/metrics/model_comparison.csv` |
| Note on test vs CV | ✅ CV 0.597 vs test 0.591: close, no overfitting |
| One-line justification | ✅ README |
| Problem-statement step: expected long-term value | ✅ P(buy again) × average spend of returning customers; test totals within 3.4% |

## Unit 6 — Prediction Pipeline & Deployment ✅

| Checkpoint | Where |
|---|---|
| `CustomData` class with `to_dataframe()` (+ `**other_fields`): form inputs → 1-row DataFrame with the columns the preprocessor expects; errors wrapped in `CustomException` | ✅ `src/pipeline/predict_pipeline.py` *(purchase-history fields instead of churn fields; 3 features calculated as in training)* |
| `PredictPipeline`: loads `artifacts/preprocessor.pkl` + `artifacts/model.pkl` | ✅ |
| Uses `transform()`, not `fit_transform()` | ✅ |
| Returns predicted class and probability of class 1 | ✅ *chance of buying again*, shown as "Likely / Unlikely to buy again" with the % to one decimal, plus expected value = chance × BRL 167.44 |
| `app.py`: `/` renders the form, `/predict` (POST) reads the form, converts types, predicts, shows result with % | ✅ (+ `/api/predict` JSON and `/health`) |
| Runs on `host="0.0.0.0"`, `port=5000`, `debug=True` under `__main__` | ✅ |
| `templates/index.html`: an input for every model feature, dropdowns, Jinja result block | ✅ |
| Local test: `python app.py` → `http://localhost:5000` gives a sensible prediction | ✅ loyal recent customer ≈ 14% (5.5× average), one-time old customer ≈ 0.8% |
| Rejects missing or invalid input without crashing | ✅ server-side checks with messages (status 400), tested in `tests/test_predict_pipeline.py` |
| `flask` and `gunicorn` in `requirements.txt` | ✅ (+ `pandas`, `numpy`, `scikit-learn` pinned, `.python-version` 3.11.9) |
| Deployed on Render: build `pip install -r requirements.txt`, start `gunicorn app:app` | ✅ https://e-commerce-customer-lifetime-value.onrender.com/ |
| README updated with the live link and a one-paragraph summary | ✅ |
| Walkthrough: dataset, baseline, final model and why it was chosen | ✅ presentation + README |
