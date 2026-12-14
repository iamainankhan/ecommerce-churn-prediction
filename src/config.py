"""Central configuration for paths, constants, and modeling defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw_ecommerce_churn.xlsx"
RAW_SHEET_NAME = "E Comm"
CLEANED_DATA_PATH = DATA_DIR / "cleaned_ecommerce_churn.csv"

VIS_DIR = PROJECT_ROOT / "visualizations"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET_COL = "Churn"
ID_COL = "CustomerID"

CATEGORICAL_COLS = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferredOrderCat",
    "MaritalStatus",
]

ORDINAL_COLS = [
    "CityTier",
    "SatisfactionScore",
]

BINARY_COLS = [
    "Complain",
]

NUMERIC_CONTINUOUS_COLS = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "NumberOfAddress",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]

MISSING_PRONE_COLS = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
]

OUTLIER_CLIP_COLS = [
    "Tenure",
    "WarehouseToHome",
    "NumberOfAddress",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
]
