"""Data ingestion, schema standardization, deduplication, and cleaning utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import pandas as pd

from src.config import CLEANED_DATA_PATH, ID_COL, RAW_DATA_PATH, RAW_SHEET_NAME, TARGET_COL

COLUMN_RENAME_MAP: Dict[str, str] = {
    "PreferedOrderCat": "PreferredOrderCat",
}

CATEGORY_STANDARDIZATION: Dict[str, Dict[str, str]] = {
    "PreferredLoginDevice": {
        "Phone": "Mobile Phone",
    },
    "PreferredPaymentMode": {
        "COD": "Cash on Delivery",
        "CC": "Credit Card",
    },
    "PreferredOrderCat": {
        "Mobile": "Mobile Phone",
    },
}


@dataclass
class CleaningReport:
    """Summary statistics from the data cleaning pipeline."""

    raw_rows: int
    raw_cols: int
    duplicates_removed: int
    cleaned_rows: int
    cleaned_cols: int
    raw_churn_rate: float
    cleaned_churn_rate: float
    missing_counts_before: Dict[str, int]


def load_raw_data(
    path: Path = RAW_DATA_PATH, sheet_name: str = RAW_SHEET_NAME
) -> pd.DataFrame:
    """Load the raw Excel dataset from disk."""
    return pd.read_excel(path, sheet_name=sheet_name)


def standardize_schema_and_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Rename misspelled columns and unify redundant category labels."""
    cleaned = df.copy()
    cleaned = cleaned.rename(columns=COLUMN_RENAME_MAP)

    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    for col, mapping in CATEGORY_STANDARDIZATION.items():
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace(mapping)

    return cleaned


def remove_feature_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Remove exact duplicate customer profiles ignoring CustomerID.

    In the raw dataset, 556 rows are exact ID-shifted copies of earlier records.
    Removing them prevents train-test data leakage.
    """
    subset_cols = [c for c in df.columns if c != ID_COL]
    before_count = len(df)
    deduped = df.drop_duplicates(subset=subset_cols, keep="first").reset_index(drop=True)
    removed = before_count - len(deduped)
    return deduped, removed


def clean_dataset(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = CLEANED_DATA_PATH,
    save: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Run full deterministic data cleaning without train-test leakage."""
    raw_df = load_raw_data(raw_path)
    missing_before = {
        col: int(cnt) for col, cnt in raw_df.isna().sum().items() if cnt > 0
    }
    raw_churn_rate = float(raw_df[TARGET_COL].mean())

    standardized_df = standardize_schema_and_labels(raw_df)
    cleaned_df, dup_removed = remove_feature_duplicates(standardized_df)

    # Enforce integer types where non-null discrete values belong
    int_cols = [ID_COL, TARGET_COL, "CityTier", "NumberOfDeviceRegistered",
                "SatisfactionScore", "NumberOfAddress", "Complain"]
    for col in int_cols:
        cleaned_df[col] = cleaned_df[col].astype(int)

    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(output_path, index=False)

    report = CleaningReport(
        raw_rows=len(raw_df),
        raw_cols=raw_df.shape[1],
        duplicates_removed=dup_removed,
        cleaned_rows=len(cleaned_df),
        cleaned_cols=cleaned_df.shape[1],
        raw_churn_rate=raw_churn_rate,
        cleaned_churn_rate=float(cleaned_df[TARGET_COL].mean()),
        missing_counts_before=missing_before,
    )
    return cleaned_df, report


if __name__ == "__main__":
    df_clean, rep = clean_dataset()
    print(rep)
    print(df_clean.head())
