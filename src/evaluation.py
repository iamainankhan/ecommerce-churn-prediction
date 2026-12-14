"""Model evaluation plots, confusion matrices, SHAP explainability, and retention insights."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import TARGET_COL, VIS_DIR

sns.set_theme(style="whitegrid", context="notebook")


def plot_imbalance_comparison(imb_df: pd.DataFrame, out_path: Path) -> None:
    """Plot CV ROC-AUC and F1 across imbalance strategies."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(
        data=imb_df,
        x="Model",
        y="CV_ROC_AUC",
        hue="Imbalance_Strategy",
        palette="Set2",
        ax=axes[0],
        edgecolor="black",
    )
    axes[0].set_title("5-Fold CV ROC-AUC by Imbalance Strategy", fontsize=12, fontweight="bold")
    axes[0].set_ylim(0.75, 1.0)
    axes[0].set_ylabel("ROC-AUC")

    sns.barplot(
        data=imb_df,
        x="Model",
        y="CV_F1",
        hue="Imbalance_Strategy",
        palette="Set2",
        ax=axes[1],
        edgecolor="black",
    )
    axes[1].set_title("5-Fold CV F1-Score by Imbalance Strategy", fontsize=12, fontweight="bold")
    axes[1].set_ylim(0.4, 0.95)
    axes[1].set_ylabel("F1-Score")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_pr_curves(
    pipes: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_path: Path,
    title_prefix: str = "Baseline Models",
) -> None:
    """Plot overlaid ROC and Precision-Recall curves on the held-out test set."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for name, pipe in pipes.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_val = roc_auc_score(y_test, y_prob)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_val = average_precision_score(y_test, y_prob)
        axes[1].plot(rec, prec, linewidth=2, label=f"{name} (AP = {pr_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random (0.500)")
    axes[0].set_title(f"{title_prefix} — ROC Curves (Test Set)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    baseline_pos = float(y_test.mean())
    axes[1].axhline(baseline_pos, color="k", linestyle="--", alpha=0.6, label=f"No Skill ({baseline_pos:.3f})")
    axes[1].set_title(f"{title_prefix} — Precision-Recall Curves (Test Set)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    tuned_pipes: Dict[str, Pipeline],
    tuned_details: Dict[str, Dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_path: Path,
) -> Dict[str, List[List[int]]]:
    """Plot 2x2 confusion matrices for all 4 tuned models at their CV-optimal thresholds."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.ravel()
    cm_dict: Dict[str, List[List[int]]] = {}

    for ax, (name, pipe) in zip(axes, tuned_pipes.items()):
        thresh = tuned_details[name]["optimal_cv_threshold"]
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= thresh).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        cm_dict[name] = cm.tolist()

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=["Retained (0)", "Churned (1)"]
        )
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{name}\n(Threshold = {thresh:.2f})", fontsize=11, fontweight="bold")
        ax.grid(False)

    fig.suptitle("Confusion Matrices of Tuned Classification Models (Test Set)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return cm_dict


def plot_feature_selection_and_importance(
    ranking_df: pd.DataFrame,
    best_pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_path: Path,
) -> pd.DataFrame:
    """Plot top consensus feature rankings alongside test-set permutation importance."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    top_rank = ranking_df.head(15).iloc[::-1]
    axes[0].barh(top_rank["Feature"], top_rank["Consensus_Score"], color="#2B5B84", edgecolor="black")
    axes[0].set_title("Top 15 Features by Training Consensus Score\n(MI + L1 Logistic + RF)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Normalized Consensus Importance Score")

    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=42,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance_Mean": perm.importances_mean,
            "Importance_Std": perm.importances_std,
        }
    ).sort_values("Importance_Mean", ascending=False)

    top_perm = perm_df.head(15).iloc[::-1]
    axes[1].barh(
        top_perm["Feature"],
        top_perm["Importance_Mean"],
        xerr=top_perm["Importance_Std"],
        color="#D95F02",
        edgecolor="black",
        alpha=0.9,
    )
    axes[1].set_title("Raw Feature Permutation Importance (Test ROC-AUC Drop)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Mean Decrease in ROC-AUC")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return perm_df.reset_index(drop=True)


def plot_shap_summary(
    best_pipe: Pipeline, X_test: pd.DataFrame, out_path: Path
) -> pd.DataFrame:
    """Compute and plot SHAP feature impact summary for the best tuned tree model."""
    # Transform X_test through all steps before final classifier
    X_transformed = X_test.copy()
    for step_name, step in best_pipe.steps[:-1]:
        X_transformed = step.transform(X_transformed)

    clf = best_pipe.steps[-1][1]
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_transformed)

    # LightGBM binary classifiers may return list [class0, class1] in older versions or 2D array
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    elif shap_values.ndim == 3:
        shap_vals = shap_values[:, :, 1]
    else:
        shap_vals = shap_values

    plt.figure(figsize=(11, 7))
    shap.summary_plot(shap_vals, X_transformed, max_display=15, show=False)
    plt.title("SHAP Summary — Top Drivers of Customer Churn", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    shap_df = pd.DataFrame(
        {
            "Feature": X_transformed.columns,
            "Mean_Abs_SHAP": np.abs(shap_vals).mean(axis=0),
        }
    ).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    return shap_df


def plot_risk_segments_and_lift(
    df_clean: pd.DataFrame,
    best_pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_path: Path,
) -> Dict[str, Any]:
    """Plot actionable business risk segments and decile lift chart."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel A: Churn Rate by Tenure Cohort
    tenure_df = df_clean[["Tenure", TARGET_COL]].dropna().copy()
    tenure_df["TenureBucket"] = pd.cut(
        tenure_df["Tenure"],
        bins=[-0.1, 1, 3, 6, 12, 24, 100],
        labels=["0-1m", "2-3m", "4-6m", "7-12m", "13-24m", "25m+"],
    )
    t_grp = tenure_df.groupby("TenureBucket", observed=False)[TARGET_COL].agg(["mean", "count"])
    bars = axes[0].bar(t_grp.index.astype(str), t_grp["mean"] * 100, color="#D95F02", edgecolor="black", alpha=0.88)
    for bar, (_, r) in zip(bars, t_grp.iterrows()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{r['mean']*100:.1f}%\n(n={int(r['count'])})",
            ha="center",
            fontsize=8.5,
        )
    axes[0].set_ylim(0, t_grp["mean"].max() * 125)
    axes[0].set_title("Churn Rate by Tenure Lifecycle Stage", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_xlabel("Customer Tenure")

    # Panel B: Complain x PreferredOrderCat Heatmap
    piv = df_clean.pivot_table(
        index="PreferredOrderCat", columns="Complain", values=TARGET_COL, aggfunc="mean"
    ) * 100
    piv.columns = ["No Complaint (0)", "Complaint Raised (1)"]
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[1], linewidths=0.5)
    axes[1].set_title("Churn Rate (%): Category × Complaint", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("")

    # Panel C: Decile Capture / Gain Chart on Held-Out Test Set
    y_prob = best_pipe.predict_proba(X_test)[:, 1]
    eval_df = pd.DataFrame({"y": y_test.values, "prob": y_prob}).sort_values("prob", ascending=False).reset_index(drop=True)
    eval_df["decile"] = pd.qcut(eval_df.index + 1, 10, labels=[f"D{i}" for i in range(1, 11)])
    dec_grp = eval_df.groupby("decile", observed=False)["y"].agg(["sum", "count", "mean"])
    total_churners = eval_df["y"].sum()
    dec_grp["cum_capture"] = dec_grp["sum"].cumsum() / total_churners * 100

    axes[2].bar(dec_grp.index.astype(str), dec_grp["mean"] * 100, color="#2B5B84", edgecolor="black", alpha=0.85, label="Decile Churn Rate (%)")
    ax2 = axes[2].twinx()
    ax2.plot(dec_grp.index.astype(str), dec_grp["cum_capture"], color="#D95F02", marker="o", linewidth=2.2, label="Cumulative Churn Capture (%)")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Cumulative Churn Capture (%)", color="#D95F02")
    axes[2].set_ylabel("Decile Churn Rate (%)", color="#2B5B84")
    axes[2].set_xlabel("Risk Decile (D1 = Highest Risk)")
    axes[2].set_title("Test Set Churn Risk Deciles & Capture Gain", fontsize=11, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "top_decile_churn_rate": round(float(dec_grp.iloc[0]["mean"]), 4),
        "top_20pct_churn_capture": round(float(dec_grp.iloc[1]["cum_capture"]), 2),
        "top_30pct_churn_capture": round(float(dec_grp.iloc[2]["cum_capture"]), 2),
        "tenure_0_1m_churn_rate": round(float(t_grp.loc["0-1m", "mean"]), 4),
        "tenure_25m_plus_churn_rate": round(float(t_grp.loc["25m+", "mean"]), 4),
    }
