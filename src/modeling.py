"""Model training, imbalance handling comparison, hyperparameter tuning, and threshold selection."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import CV_FOLDS, RANDOM_STATE
from src.feature_engineering import build_preprocessor_steps


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Select a fixed subset of columns from a pandas DataFrame."""

    def __init__(self, columns: List[str]) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ColumnSelector":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns]


def _make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def evaluate_imbalance_strategies(
    X_train: pd.DataFrame, y_train: pd.Series
) -> pd.DataFrame:
    """
    Compare None (baseline), Class-Weighting, and SMOTE (inside CV folds)
    across Logistic Regression, Random Forest, and LightGBM.
    """
    cv = _make_cv()
    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }

    configs = [
        ("LogisticRegression", "None", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), False),
        ("LogisticRegression", "Class_Weight", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE), False),
        ("LogisticRegression", "SMOTE", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), True),
        ("RandomForest", "None", RandomForestClassifier(n_estimators=250, random_state=RANDOM_STATE, n_jobs=-1), False),
        ("RandomForest", "Class_Weight", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1), False),
        ("RandomForest", "SMOTE", RandomForestClassifier(n_estimators=250, random_state=RANDOM_STATE, n_jobs=-1), True),
        ("LightGBM", "None", LGBMClassifier(n_estimators=250, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1), False),
        ("LightGBM", "Class_Weight", LGBMClassifier(n_estimators=250, scale_pos_weight=neg_pos_ratio, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1), False),
        ("LightGBM", "SMOTE", LGBMClassifier(n_estimators=250, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1), True),
    ]

    rows = []
    for model_name, strat_name, clf, use_smote in configs:
        steps: List[Tuple[str, Any]] = list(build_preprocessor_steps(scale_numeric=True))
        if use_smote:
            steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
            steps.append(("clf", clf))
            pipe = ImbPipeline(steps=steps)
        else:
            steps.append(("clf", clf))
            pipe = Pipeline(steps=steps)

        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "Model": model_name,
                "Imbalance_Strategy": strat_name,
                "CV_ROC_AUC": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                "CV_PR_AUC": round(float(np.mean(cv_res["test_pr_auc"])), 4),
                "CV_F1": round(float(np.mean(cv_res["test_f1"])), 4),
                "CV_Precision": round(float(np.mean(cv_res["test_precision"])), 4),
                "CV_Recall": round(float(np.mean(cv_res["test_recall"])), 4),
            }
        )
    return pd.DataFrame(rows)


def evaluate_feature_selection_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_ranking: pd.DataFrame,
    top_k_list: List[int] | None = None,
) -> pd.DataFrame:
    """Compare full engineered feature set vs top-K consensus-selected features."""
    if top_k_list is None:
        top_k_list = [15, 22, 28, len(feature_ranking)]

    cv = _make_cv()
    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    rows = []

    for k in top_k_list:
        selected_cols = feature_ranking["Feature"].head(k).tolist()
        label = f"Top_{k}" if k < len(feature_ranking) else f"All_{k}"

        for name, clf in [
            ("LogisticRegression", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
            ("LightGBM", LGBMClassifier(n_estimators=250, scale_pos_weight=neg_pos_ratio, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)),
        ]:
            pipe = Pipeline(
                steps=[
                    *build_preprocessor_steps(scale_numeric=True),
                    ("selector", ColumnSelector(selected_cols)),
                    ("clf", clf),
                ]
            )
            cv_res = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring={"roc_auc": "roc_auc", "f1": "f1"},
                n_jobs=-1,
            )
            rows.append(
                {
                    "Feature_Set": label,
                    "Num_Features": len(selected_cols),
                    "Model": name,
                    "CV_ROC_AUC": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                    "CV_F1": round(float(np.mean(cv_res["test_f1"])), 4),
                }
            )
    return pd.DataFrame(rows)


def build_baseline_models(neg_pos_ratio: float) -> Dict[str, Any]:
    """Instantiate 6 diverse classification model families."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=neg_pos_ratio,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            scale_pos_weight=neg_pos_ratio,
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1,
        ),
    }


def train_and_compare_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    selected_features: List[str] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline]]:
    """Train 6 baseline models with 5-fold CV and evaluate on held-out test set."""
    cv = _make_cv()
    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    models = build_baseline_models(neg_pos_ratio)

    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }

    rows = []
    fitted_pipes: Dict[str, Pipeline] = {}

    for name, clf in models.items():
        steps: List[Tuple[str, Any]] = list(build_preprocessor_steps(scale_numeric=True))
        if selected_features is not None:
            steps.append(("selector", ColumnSelector(selected_features)))
        steps.append(("clf", clf))
        pipe = Pipeline(steps=steps)

        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        rows.append(
            {
                "Model": name,
                "CV_ROC_AUC": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                "CV_F1": round(float(np.mean(cv_res["test_f1"])), 4),
                "Test_Precision": round(float(precision_score(y_test, y_pred)), 4),
                "Test_Recall": round(float(recall_score(y_test, y_pred)), 4),
                "Test_F1": round(float(f1_score(y_test, y_pred)), 4),
                "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
                "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
                "Test_Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            }
        )

    results_df = pd.DataFrame(rows).sort_values("Test_ROC_AUC", ascending=False).reset_index(drop=True)
    return results_df, fitted_pipes


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the probability threshold on out-of-fold CV predictions maximizing F1."""
    thresholds = np.linspace(0.15, 0.85, 141)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        score = f1_score(y_true, (y_prob >= t).astype(int))
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 4)


def tune_selected_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    selected_features: List[str] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], Dict[str, Dict[str, Any]]]:
    """
    Tune Logistic Regression, Random Forest, XGBoost, and LightGBM via RandomizedSearchCV,
    plus optimize classification threshold via out-of-fold CV predictions.
    """
    cv = _make_cv()
    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

    def _make_pipe(clf: Any) -> Pipeline:
        steps: List[Tuple[str, Any]] = list(build_preprocessor_steps(scale_numeric=True))
        if selected_features is not None:
            steps.append(("selector", ColumnSelector(selected_features)))
        steps.append(("clf", clf))
        return Pipeline(steps=steps)

    search_specs = {
        "Logistic Regression (Tuned)": (
            LogisticRegression(max_iter=3000, solver="saga", random_state=RANDOM_STATE),
            {
                "clf__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
                "clf__penalty": ["l1", "l2"],
                "clf__class_weight": ["balanced", None],
            },
            16,
        ),
        "Random Forest (Tuned)": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "clf__n_estimators": [300, 500, 700],
                "clf__max_depth": [8, 12, 16, 20, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2", 0.5],
                "clf__class_weight": ["balanced", "balanced_subsample"],
            },
            25,
        ),
        "XGBoost (Tuned)": (
            XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
            {
                "clf__n_estimators": [250, 400, 600],
                "clf__learning_rate": [0.02, 0.04, 0.06, 0.1],
                "clf__max_depth": [3, 4, 5, 6, 7],
                "clf__min_child_weight": [1, 3, 5],
                "clf__subsample": [0.75, 0.85, 0.95],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
                "clf__reg_alpha": [0.0, 0.1, 0.5],
                "clf__reg_lambda": [1.0, 2.0, 5.0],
                "clf__scale_pos_weight": [1.0, neg_pos_ratio],
            },
            30,
        ),
        "LightGBM (Tuned)": (
            LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
            {
                "clf__n_estimators": [250, 400, 600],
                "clf__learning_rate": [0.02, 0.04, 0.06, 0.1],
                "clf__num_leaves": [15, 31, 45, 63],
                "clf__max_depth": [-1, 5, 7, 10],
                "clf__min_child_samples": [10, 20, 35],
                "clf__subsample": [0.75, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
                "clf__reg_alpha": [0.0, 0.1, 0.5],
                "clf__reg_lambda": [0.0, 1.0, 3.0],
                "clf__scale_pos_weight": [1.0, neg_pos_ratio],
            },
            30,
        ),
    }

    rows = []
    tuned_pipes: Dict[str, Pipeline] = {}
    best_details: Dict[str, Dict[str, Any]] = {}

    for name, (base_clf, param_dist, n_iter) in search_specs.items():
        search = RandomizedSearchCV(
            estimator=_make_pipe(base_clf),
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        tuned_pipes[name] = best_pipe

        # Out-of-fold CV probabilities for leak-free threshold optimization
        oof_probs = cross_val_predict(
            best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        opt_thresh = find_optimal_f1_threshold(y_train.to_numpy(), oof_probs)

        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        y_pred_default = (y_prob >= 0.5).astype(int)
        y_pred_opt = (y_prob >= opt_thresh).astype(int)

        best_details[name] = {
            "best_cv_roc_auc": round(float(search.best_score_), 4),
            "best_params": {
                k.replace("clf__", ""): v for k, v in search.best_params_.items()
            },
            "optimal_cv_threshold": opt_thresh,
        }

        rows.append(
            {
                "Model": name,
                "CV_ROC_AUC": round(float(search.best_score_), 4),
                "Optimal_Threshold": opt_thresh,
                "Precision_at_0.50": round(float(precision_score(y_test, y_pred_default)), 4),
                "Recall_at_0.50": round(float(recall_score(y_test, y_pred_default)), 4),
                "F1_at_0.50": round(float(f1_score(y_test, y_pred_default)), 4),
                "Test_Precision": round(float(precision_score(y_test, y_pred_opt)), 4),
                "Test_Recall": round(float(recall_score(y_test, y_pred_opt)), 4),
                "Test_F1": round(float(f1_score(y_test, y_pred_opt)), 4),
                "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
                "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
                "Test_Accuracy": round(float(accuracy_score(y_test, y_pred_opt)), 4),
            }
        )

    tuned_df = pd.DataFrame(rows).sort_values("Test_ROC_AUC", ascending=False).reset_index(drop=True)
    return tuned_df, tuned_pipes, best_details
