"""
E-commerce CLV — Model Trainer (Unit 5)
=======================================
Follows the course steps:
  1. Shortlist: LogisticRegression, RandomForestClassifier, XGBClassifier
  2. Compare them with 5-fold cross-validation on the TRAIN split (ROC AUC)
  3. Tune ONLY the best one with GridSearchCV
  4. Touch the test set ONCE: ROC AUC + classification_report
  5. Save the winner to artifacts/model.pkl

Why classifiers? The value we want is money, but 97.5% of customers spend
nothing after the cut-off, so regression models predicting the money directly
fail (CV R2 -0.008 / -0.167 / -0.259 for Linear / RandomForest / XGBoost,
notebook 06). The problem is split in two instead:
  1. Will the customer buy again in the next 12 months? (Yes/No) -> these classifiers
  2. x the average 12-month spend of a returning customer       -> expected long-term value
(see model_evaluation.expected_value).
"""

import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from xgboost import XGBClassifier

from src.components.model_evaluation import classification_metrics
from src.config.config import PARAM_GRIDS, SCORING
from src.entity.config_entity import ModelTrainerConfig
from src.exception import CustomException
from src.logger import logging
from src.utils import save_json, save_object

MODEL_LABELS = {
    "logistic_regression": "LogisticRegression",
    "random_forest": "RandomForest",
    "xgboost": "XGBoost",
}


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig = ModelTrainerConfig()):
        self.config = config

    def get_candidate_models(self) -> dict:
        rs = self.config.random_state
        return {
            "logistic_regression": LogisticRegression(max_iter=1000),
            "random_forest": RandomForestClassifier(random_state=rs),
            "xgboost": XGBClassifier(eval_metric="logloss", random_state=rs),
        }

    def compare_models(self, X_train, y_train) -> dict:
        """Step 2: mean CV AUC for every candidate (train split only)."""
        scores = {}
        for name, model in self.get_candidate_models().items():
            cv = cross_val_score(model, X_train, y_train, cv=self.config.cv_folds, scoring=SCORING)
            scores[name] = float(cv.mean())
            logging.info(f"{name}: mean CV AUC = {scores[name]:.4f}")
            print(f"{MODEL_LABELS[name]:20s} mean CV AUC = {scores[name]:.4f}")
        return scores

    def tune_model(self, name: str, X_train, y_train) -> GridSearchCV:
        """Step 3: grid search on the best candidate only."""
        search = GridSearchCV(
            self.get_candidate_models()[name],
            PARAM_GRIDS[name],
            cv=self.config.cv_folds,
            scoring=SCORING,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        logging.info(f"Tuned {name}: {search.best_params_}, CV AUC {search.best_score_:.4f}")
        return search

    def initiate_model_trainer(self, X_train, y_train, X_test, y_test) -> dict:
        try:
            cv_scores = self.compare_models(X_train, y_train)
            best_name = max(cv_scores, key=cv_scores.get)
            print(f"\nBest before tuning: {MODEL_LABELS[best_name]}")

            search = self.tune_model(best_name, X_train, y_train)
            best_model = search.best_estimator_
            print(f"Best params      : {search.best_params_}")
            print(f"CV AUC after tune: {search.best_score_:.4f}")

            # Step 4: the first and only time the test set is used
            prob = best_model.predict_proba(X_test)[:, 1]
            test_auc = roc_auc_score(y_test, prob)
            report = classification_report(y_test, best_model.predict(X_test), zero_division=0)
            test_metrics = classification_metrics(y_test, prob)
            print(f"\nFinal test AUC: {test_auc:.4f}")
            print(report)

            gap = search.best_score_ - test_auc
            note = ("close to the CV score: no sign of overfitting" if abs(gap) <= 0.05
                    else "noticeably lower than CV: possible overfitting" if gap > 0
                    else "higher than CV: the test split happened to be a little easier")
            print(f"CV AUC {search.best_score_:.4f} vs test AUC {test_auc:.4f}: {note}")
            if gap > 0.05:
                logging.warning(f"Test AUC is {gap:.3f} below CV AUC: possible overfitting")

            comparison = pd.DataFrame([
                {
                    "Model": MODEL_LABELS[name],
                    "CV AUC (before tuning)": round(score, 4),
                    "Test AUC (after tuning)": round(test_auc, 4) if name == best_name else None,
                    "Selected": "Yes" if name == best_name else "",
                }
                for name, score in cv_scores.items()
            ])

            # Step 5: save only the winner
            save_object(best_model, self.config.model_path)
            self.config.comparison_path.parent.mkdir(parents=True, exist_ok=True)
            comparison.to_csv(self.config.comparison_path, index=False)

            results = {
                "best_model": MODEL_LABELS[best_name],
                "best_params": search.best_params_,
                "cv_auc_default": cv_scores,
                "cv_auc_tuned": float(search.best_score_),
                "test_metrics": test_metrics,
                "cv_test_gap": float(gap),
                "classification_report": report,
            }
            save_json(results, self.config.metrics_path)
            results.update({"comparison": comparison, "model": best_model, "test_prob": prob})
            return results

        except Exception as e:
            raise CustomException(e, sys)
