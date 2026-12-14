# E-Commerce Customer Churn Prediction System

An end-to-end machine learning project to predict e-commerce customer churn, uncover key behavioral churn drivers using SHAP explainability, and deliver actionable retention recommendations.

## Key Highlights

- **Leakage-Free Data Cleaning:** Identified and removed **557 exact ID-shifted duplicate customer profiles** (`5,630 → 5,073` unique customers), standardized inconsistent category labels (`Phone`/`Mobile Phone`, `COD`/`Cash on Delivery`, `CC`/`Credit Card`, `Mobile`/`Mobile Phone`), and flagged **informative missingness** (`Tenure` and `WarehouseToHome` missingness correlate with ~2x higher churn).
- **Rigorous Feature Engineering & Selection:** Engineered 9 domain features (`OrdersPerTenureMonth`, `DissatisfactionRiskIndex`, `CashbackPerOrder`, `AppHoursPerDevice`, `RecencyToTenureRatio`, etc.) plus 7 missingness indicators (**44 model features** after one-hot encoding), validated via multi-method consensus ranking (Mutual Information + L1 Logistic + Random Forest) and feature-selection ablation.
- **Class Imbalance & Model Benchmarking:** Compared `None`, `Class_Weight`, and `SMOTE` strictly inside 5-fold Stratified Cross-Validation across **6 model families** (Logistic Regression, SVM-RBF, Random Forest, Extra Trees, XGBoost, LightGBM), followed by `RandomizedSearchCV` tuning and out-of-fold CV decision threshold optimization.
- **Best Model Performance (Held-Out Test Set, `n = 1,015`):**
  - **LightGBM (Tuned):** **ROC-AUC = 0.9928**, **PR-AUC = 0.9765**, **F1 = 0.9258** at `0.50` (**0.9181** at CV-optimal threshold `0.355` with **Recall = 93.45%** and **Precision = 90.23%**).
  - **XGBoost (Tuned):** **ROC-AUC = 0.9924**, **PR-AUC = 0.9752**, **F1 = 0.9174** (**Precision = 94.34%**, **Recall = 89.29%**).
- **High-ROI Targeting:** The top 20% highest-risk predicted customers capture **95.83%** of all actual churners, with the top decile (D1) exhibiting a **100.0%** churn rate.

---

## Project Structure

```text
ecommerce-churn-prediction/
├── data/
│   ├── raw_ecommerce_churn.xlsx       # Original dataset (5,630 rows, 20 columns + Data Dict)
│   ├── cleaned_ecommerce_churn.csv    # Deduplicated & standardized dataset (5,073 rows)
│   ├── feature_dictionary.md          # Complete data & engineered feature documentation
│   ├── feature_ranking.csv            # Consensus feature ranking table
│   ├── pipeline_results.json          # Full reproducible metrics & statistical test outputs
│   └── best_churn_model.joblib        # Serialized best tuned LightGBM pipeline
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb      # Executed notebook: audit, cleaning & statistical EDA
│   └── 02_modeling_and_evaluation.ipynb # Executed notebook: modeling, tuning, SHAP & evaluation
├── src/
│   ├── __init__.py
│   ├── config.py                      # Central paths, column groups, and random seeds
│   ├── data_cleaning.py               # Schema standardization & deduplication
│   ├── eda.py                         # Hypothesis tests (Mann-Whitney U, Chi-Square) & EDA plots
│   ├── feature_engineering.py         # Leakage-free ChurnFeatureEngineer & consensus ranking
│   ├── modeling.py                    # Imbalance strategies, 6 baselines, RandomizedSearchCV & threshold tuning
│   ├── evaluation.py                  # ROC/PR curves, confusion matrices, SHAP, decile lift charts
│   └── run_pipeline.py                # End-to-end CLI pipeline orchestrator
├── visualizations/                    # 11 publication-quality charts (PNG, 200 DPI)
├── README.md
├── requirements.txt
└── report.md                          # Detailed technical & business recommendation report
```

---

## Quick Start

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
```bash
python -m src.run_pipeline
```
This reproduces data cleaning, statistical EDA, feature engineering, imbalance comparison, 6-model benchmarking, hyperparameter tuning, SHAP explainability, all 11 charts in `visualizations/`, and `data/pipeline_results.json`.

### 3. Explore the Executed Notebooks
Open `notebooks/01_eda_and_cleaning.ipynb` and `notebooks/02_modeling_and_evaluation.ipynb` in JupyterLab or VS Code to inspect step-by-step outputs and plots.

---

## Summary of Model Results (Held-Out Test Set)

| Model | CV ROC-AUC | Threshold | Precision | Recall | F1-Score | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (Tuned)** | **0.9823** | 0.355 (CV-opt) | 0.9023 | **0.9345** | 0.9181 | **0.9928** | **0.9765** |
| **LightGBM (Tuned @ 0.50)** | **0.9823** | 0.500 | 0.9231 | 0.9286 | **0.9258** | **0.9928** | **0.9765** |
| **XGBoost (Tuned)** | 0.9794 | 0.475 (CV-opt) | **0.9434** | 0.8929 | 0.9174 | 0.9924 | 0.9752 |
| **Random Forest (Tuned)** | 0.9781 | 0.375 (CV-opt) | 0.8793 | 0.9107 | 0.8947 | 0.9879 | 0.9596 |
| **Logistic Regression (Tuned)** | 0.9054 | 0.335 (CV-opt) | 0.6051 | 0.7024 | 0.6501 | 0.8892 | 0.7201 |

For full methodology, statistical tests, confusion matrices, SHAP interpretation, and strategic retention recommendations, see **[report.md](report.md)**.
