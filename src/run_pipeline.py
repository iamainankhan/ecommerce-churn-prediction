"""End-to-end E-Commerce Customer Churn Prediction pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, ID_COL, RANDOM_STATE, TARGET_COL, TEST_SIZE, VIS_DIR
from src.data_cleaning import clean_dataset
from src.eda import run_eda
from src.evaluation import (
    plot_confusion_matrices,
    plot_feature_selection_and_importance,
    plot_imbalance_comparison,
    plot_risk_segments_and_lift,
    plot_roc_and_pr_curves,
    plot_shap_summary,
)
from src.feature_engineering import rank_features
from src.modeling import (
    evaluate_feature_selection_ablation,
    evaluate_imbalance_strategies,
    train_and_compare_baselines,
    tune_selected_models,
)


def main() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Cleaning raw dataset...")
    df_clean, clean_report = clean_dataset(save=True)
    print(f"   Raw rows: {clean_report.raw_rows} -> Cleaned rows: {clean_report.cleaned_rows} "
          f"(removed {clean_report.duplicates_removed} duplicates)")

    print("2. Running statistical EDA & generating EDA charts...")
    eda_res = run_eda(df_clean, VIS_DIR)

    print("3. Creating stratified 80/20 train/test split...")
    X = df_clean.drop(columns=[TARGET_COL, ID_COL])
    y = df_clean[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"   Train: {len(X_train)} (churn={y_train.mean():.4f}), Test: {len(X_test)} (churn={y_test.mean():.4f})")

    print("4. Ranking features & evaluating feature selection...")
    ranking_df, X_train_proc = rank_features(X_train, y_train)
    fs_ablation = evaluate_feature_selection_ablation(X_train, y_train, ranking_df)
    print(fs_ablation.to_string(index=False))

    # Choose best feature subset if Top-K beats or matches All; use Top-28 if competitive or All if higher
    lgb_fs = fs_ablation[fs_ablation["Model"] == "LightGBM"].sort_values("CV_ROC_AUC", ascending=False)
    best_fs_row = lgb_fs.iloc[0]
    best_k = int(best_fs_row["Num_Features"])
    selected_features = ranking_df["Feature"].head(best_k).tolist()
    print(f"   Selected feature set: {best_fs_row['Feature_Set']} ({best_k} features, CV ROC-AUC={best_fs_row['CV_ROC_AUC']})")

    print("5. Comparing class imbalance strategies (None vs Class Weight vs SMOTE)...")
    imb_df = evaluate_imbalance_strategies(X_train, y_train)
    print(imb_df.to_string(index=False))
    plot_imbalance_comparison(imb_df, VIS_DIR / "05_imbalance_strategy_comparison.png")

    print("6. Training & comparing 6 baseline classification models...")
    baseline_df, baseline_pipes = train_and_compare_baselines(
        X_train, y_train, X_test, y_test, selected_features=selected_features
    )
    print(baseline_df.to_string(index=False))
    plot_roc_and_pr_curves(
        baseline_pipes,
        X_test,
        y_test,
        VIS_DIR / "06_baseline_roc_pr_curves.png",
        title_prefix="Baseline Models (6 Families)",
    )

    print("7. Tuning selected models & optimizing classification thresholds...")
    tuned_df, tuned_pipes, tuned_details = tune_selected_models(
        X_train, y_train, X_test, y_test, selected_features=selected_features
    )
    print(tuned_df.to_string(index=False))

    plot_roc_and_pr_curves(
        tuned_pipes,
        X_test,
        y_test,
        VIS_DIR / "07_tuned_roc_pr_curves.png",
        title_prefix="Tuned Models",
    )
    cm_dict = plot_confusion_matrices(
        tuned_pipes,
        tuned_details,
        X_test,
        y_test,
        VIS_DIR / "08_confusion_matrices_tuned_models.png",
    )

    # Best model by Test ROC-AUC (or CV ROC-AUC — check top row)
    best_model_name = str(tuned_df.iloc[0]["Model"])
    best_pipe = tuned_pipes[best_model_name]
    print(f"8. Explaining best model ({best_model_name}) with Permutation Importance & SHAP...")
    perm_df = plot_feature_selection_and_importance(
        ranking_df,
        best_pipe,
        X_test,
        y_test,
        VIS_DIR / "09_feature_importance_and_selection.png",
    )
    shap_df = plot_shap_summary(
        best_pipe, X_test, VIS_DIR / "10_shap_summary_drivers.png"
    )
    segment_metrics = plot_risk_segments_and_lift(
        df_clean,
        best_pipe,
        X_test,
        y_test,
        VIS_DIR / "11_risk_segments_and_decile_lift.png",
    )

    # Save best model & full metrics summary inside data/
    joblib.dump(best_pipe, DATA_DIR / "best_churn_model.joblib")
    ranking_df.to_csv(DATA_DIR / "feature_ranking.csv", index=False)

    summary = {
        "cleaning_report": asdict(clean_report),
        "split_info": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
            "total_engineered_features": int(X_train_proc.shape[1]),
            "selected_features_count": int(len(selected_features)),
            "selected_feature_set_name": str(best_fs_row["Feature_Set"]),
        },
        "eda_numerical_tests": eda_res["numerical_tests"].to_dict(orient="records"),
        "eda_categorical_tests": eda_res["categorical_tests"].to_dict(orient="records"),
        "eda_missingness_tests": eda_res["missingness_tests"].to_dict(orient="records"),
        "feature_selection_ablation": fs_ablation.to_dict(orient="records"),
        "imbalance_comparison": imb_df.to_dict(orient="records"),
        "baseline_comparison": baseline_df.to_dict(orient="records"),
        "tuned_comparison": tuned_df.to_dict(orient="records"),
        "tuned_details": tuned_details,
        "confusion_matrices": cm_dict,
        "best_model_name": best_model_name,
        "top_15_shap_features": shap_df.head(15).to_dict(orient="records"),
        "top_15_permutation_features": perm_df.head(15).to_dict(orient="records"),
        "segment_and_lift_metrics": segment_metrics,
    }

    with open(DATA_DIR / "pipeline_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Pipeline complete! Saved model, metrics, and 11 visualizations.")


if __name__ == "__main__":
    main()
