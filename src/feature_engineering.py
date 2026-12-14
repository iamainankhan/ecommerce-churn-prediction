"""Leakage-free feature engineering, preprocessing pipeline, and feature selection."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    ID_COL,
    MISSING_PRONE_COLS,
    NUMERIC_CONTINUOUS_COLS,
    ORDINAL_COLS,
    OUTLIER_CLIP_COLS,
    RANDOM_STATE,
)

ENGINEERED_NUMERIC_COLS = [
    "IsNewCustomer",
    "CashbackPerOrder",
    "CouponUsageRatio",
    "OrdersPerTenureMonth",
    "AppHoursPerDevice",
    "RecencyToTenureRatio",
    "DissatisfactionRiskIndex",
    "HighDistanceAndComplain",
    "AddressPerDevice",
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leakage-free transformer for missingness indicators, median imputation,
    quantile outlier capping, and domain-specific feature creation.
    """

    def __init__(self, upper_quantile: float = 0.995) -> None:
        self.upper_quantile = upper_quantile
        self.medians_: Dict[str, float] = {}
        self.upper_caps_: Dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ChurnFeatureEngineer":
        df = X.copy()
        num_cols = NUMERIC_CONTINUOUS_COLS + ORDINAL_COLS + BINARY_COLS
        self.medians_ = {
            col: float(df[col].median()) for col in num_cols if col in df.columns
        }
        self.upper_caps_ = {
            col: float(df[col].quantile(self.upper_quantile))
            for col in OUTLIER_CLIP_COLS
            if col in df.columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if ID_COL in df.columns:
            df = df.drop(columns=[ID_COL])

        # 1. Missingness indicator flags before imputation
        for col in MISSING_PRONE_COLS:
            if col in df.columns:
                df[f"{col}_is_missing"] = df[col].isna().astype(int)

        # 2. Median imputation using training medians
        for col, med in self.medians_.items():
            if col in df.columns:
                df[col] = df[col].fillna(med)

        # 3. Upper-quantile outlier capping using training thresholds
        for col, cap in self.upper_caps_.items():
            if col in df.columns:
                df[col] = df[col].clip(upper=cap)

        # 4. Domain-driven feature engineering
        df["IsNewCustomer"] = (df["Tenure"] <= 3).astype(int)
        df["CashbackPerOrder"] = df["CashbackAmount"] / (df["OrderCount"] + 1.0)
        df["CouponUsageRatio"] = df["CouponUsed"] / (df["OrderCount"] + 1.0)
        df["OrdersPerTenureMonth"] = df["OrderCount"] / (df["Tenure"] + 1.0)
        df["AppHoursPerDevice"] = df["HourSpendOnApp"] / (
            df["NumberOfDeviceRegistered"] + 1.0
        )
        df["RecencyToTenureRatio"] = df["DaySinceLastOrder"] / (
            df["Tenure"] * 30.0 + 1.0
        )
        df["DissatisfactionRiskIndex"] = df["Complain"] * (
            6.0 - df["SatisfactionScore"]
        )
        df["HighDistanceAndComplain"] = (
            (df["WarehouseToHome"] > 20.0) & (df["Complain"] == 1)
        ).astype(int)
        df["AddressPerDevice"] = df["NumberOfAddress"] / (
            df["NumberOfDeviceRegistered"] + 1.0
        )

        return df


def get_numeric_feature_list() -> List[str]:
    """Return ordered list of all numeric/ordinal/binary/engineered columns."""
    missing_flags = [f"{col}_is_missing" for col in MISSING_PRONE_COLS]
    return (
        NUMERIC_CONTINUOUS_COLS
        + ORDINAL_COLS
        + BINARY_COLS
        + missing_flags
        + ENGINEERED_NUMERIC_COLS
    )


def build_preprocessor_steps(scale_numeric: bool = True) -> List[Tuple[str, TransformerMixin]]:
    """
    Build preprocessing steps as flat (name, transformer) tuples so they work
    seamlessly in both sklearn.pipeline.Pipeline and imblearn.pipeline.Pipeline.
    """
    numeric_cols = get_numeric_feature_list()
    num_transformer = StandardScaler() if scale_numeric else "passthrough"

    column_tx = ColumnTransformer(
        transformers=[
            ("num", num_transformer, numeric_cols),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore", drop="if_binary", sparse_output=False
                ),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    column_tx.set_output(transform="pandas")

    return [
        ("feature_engineer", ChurnFeatureEngineer()),
        ("column_transform", column_tx),
    ]


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Build end-to-end preprocessing pipeline returning a clean pandas DataFrame."""
    return Pipeline(steps=build_preprocessor_steps(scale_numeric=scale_numeric))


def rank_features(
    X_train: pd.DataFrame, y_train: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit preprocessor strictly on training split and compute multi-method
    feature importance rankings (Mutual Information, L1 Logistic, Random Forest).
    """
    prep = build_preprocessor(scale_numeric=True)
    X_proc = prep.fit_transform(X_train, y_train)

    mi_scores = mutual_info_classif(X_proc, y_train, random_state=RANDOM_STATE)

    l1_lr = LogisticRegression(
        penalty="l1",
        solver="saga",
        C=0.25,
        class_weight="balanced",
        max_iter=3000,
        random_state=RANDOM_STATE,
    )
    l1_lr.fit(X_proc, y_train)
    l1_coefs = np.abs(l1_lr.coef_[0])

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_proc, y_train)
    rf_imp = rf.feature_importances_

    ranking = pd.DataFrame(
        {
            "Feature": X_proc.columns,
            "Mutual_Info": mi_scores,
            "L1_Abs_Coef": l1_coefs,
            "RF_Importance": rf_imp,
        }
    )

    # Normalize each metric to [0, 1] and compute consensus rank score
    for col in ["Mutual_Info", "L1_Abs_Coef", "RF_Importance"]:
        max_val = ranking[col].max()
        ranking[f"{col}_Norm"] = ranking[col] / max_val if max_val > 0 else 0.0

    ranking["Consensus_Score"] = ranking[
        ["Mutual_Info_Norm", "L1_Abs_Coef_Norm", "RF_Importance_Norm"]
    ].mean(axis=1)
    ranking = ranking.sort_values("Consensus_Score", ascending=False).reset_index(
        drop=True
    )

    return ranking, X_proc
