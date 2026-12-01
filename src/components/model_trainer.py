"""
E-commerce CLV — Model Trainer (Unit 5)
=======================================
1. Shortlist three regressors (linear, bagging, boosting)
2. Compare them fairly with 5-fold cross-validation on the TRAIN split
3. Tune ONLY the best one with GridSearchCV
4. Touch the test split ONCE for the final number
5. Save the winner to artifacts/model.pkl and the results to reports/metrics/

CLV is a number, so the course's classification steps are adapted:
  LogisticRegression (C) -> Ridge linear regression (alpha)
  roc_auc                -> r2   (RMSE, MAE and top-10% capture also reported)
"""

import sys

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_val_score
from xgboost import XGBRegressor

from src.components.model_evaluation import compute_metrics
from src.config.config import PARAM_GRIDS, SCORING
from src.entity.config_entity import ModelTrainerConfig
from src.exception import CustomException
from src.logger import logging
from src.utils import save_json, save_object

MODEL_LABELS = {
    "linear_regression": "Linear Regression (Ridge)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig = ModelTrainerConfig()):
        self.config = config

    def get_candidate_models(self) -> dict:
        rs = self.config.random_state
        return {
            "linear_regression": Ridge(),
            "random_forest": RandomForestRegressor(random_state=rs, n_jobs=-1),
            "xgboost": XGBRegressor(random_state=rs, n_jobs=-1),
        }

    def compare_models(self, X_train, y_train) -> dict:
        """Step 3: mean CV R2 for every candidate (train split only)."""
        scores = {}
        for name, model in self.get_candidate_models().items():
            cv = cross_val_score(model, X_train, y_train, cv=self.config.cv_folds, scoring=SCORING)
            scores[name] = float(cv.mean())
            logging.info(f"{name}: mean CV {SCORING} = {scores[name]:.4f}")
            print(f"{MODEL_LABELS[name]:28s} mean CV R2 = {scores[name]:.4f}")
        return scores

    def tune_model(self, name: str, X_train, y_train) -> GridSearchCV:
        """Step 4: grid search on the best candidate only."""
        search = GridSearchCV(
            self.get_candidate_models()[name],
            PARAM_GRIDS[name],
            cv=self.config.cv_folds,
            scoring=SCORING,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        logging.info(f"Tuned {name}: {search.best_params_}, CV {SCORING} {search.best_score_:.4f}")
        return search

    def initiate_model_trainer(self, X_train, y_train, X_test, y_test) -> dict:
        try:
            cv_scores = self.compare_models(X_train, y_train)
            best_name = max(cv_scores, key=cv_scores.get)
            print(f"\nBest before tuning: {MODEL_LABELS[best_name]}")

            search = self.tune_model(best_name, X_train, y_train)
            best_model = search.best_estimator_
            print(f"Best params      : {search.best_params_}")
            print(f"CV R2 after tune : {search.best_score_:.4f}")

            # Step 5: the only time the test split is used
            test_metrics = compute_metrics(y_test, best_model.predict(X_test))
            print("Test metrics     : " + ", ".join(f"{k}={v:.4f}" for k, v in test_metrics.items()))

            overfit_gap = search.best_score_ - test_metrics["R2"]
            if overfit_gap > 0.05:
                logging.warning(f"Test R2 is {overfit_gap:.3f} below CV R2: possible overfitting")
                print(f"WARNING: test R2 is {overfit_gap:.3f} below CV R2 (possible overfitting)")

            comparison = pd.DataFrame([
                {
                    "model": MODEL_LABELS[name],
                    "cv_r2_default": round(score, 4),
                    "cv_r2_tuned": round(search.best_score_, 4) if name == best_name else None,
                    "test_r2": round(test_metrics["R2"], 4) if name == best_name else None,
                    "selected": name == best_name,
                }
                for name, score in cv_scores.items()
            ])

            # Step 6: save only the winner
            save_object(best_model, self.config.model_path)
            self.config.comparison_path.parent.mkdir(parents=True, exist_ok=True)
            comparison.to_csv(self.config.comparison_path, index=False)

            results = {
                "best_model": MODEL_LABELS[best_name],
                "best_params": search.best_params_,
                "cv_scores_default": cv_scores,
                "cv_r2_tuned": float(search.best_score_),
                "test_metrics": test_metrics,
                "cv_test_gap": float(overfit_gap),
            }
            save_json(results, self.config.metrics_path)
            results["comparison"] = comparison
            results["model"] = best_model
            return results

        except Exception as e:
            raise CustomException(e, sys)
