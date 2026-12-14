"""Exploratory data analysis, statistical hypothesis tests, and EDA visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    CLEANED_DATA_PATH,
    ID_COL,
    MISSING_PRONE_COLS,
    NUMERIC_CONTINUOUS_COLS,
    ORDINAL_COLS,
    TARGET_COL,
    VIS_DIR,
)

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {0: "#2B5B84", 1: "#D95F02"}


def _cramers_v(confusion_matrix: pd.DataFrame) -> float:
    """Compute bias-corrected Cramer's V for categorical association."""
    chi2 = stats.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    r, k = confusion_matrix.shape
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(1, n - 1))
    r_corr = r - ((r - 1) ** 2) / max(1, n - 1)
    k_corr = k - ((k - 1) ** 2) / max(1, n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2_corr / denom)) if denom > 0 else 0.0


def compute_numerical_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run Mann-Whitney U tests comparing churned vs retained customers."""
    rows = []
    num_cols = NUMERIC_CONTINUOUS_COLS + ORDINAL_COLS
    for col in num_cols:
        g0 = df.loc[df[TARGET_COL] == 0, col].dropna()
        g1 = df.loc[df[TARGET_COL] == 1, col].dropna()
        stat, p_val = stats.mannwhitneyu(g0, g1, alternative="two-sided")
        rows.append(
            {
                "Feature": col,
                "Retained_Mean": round(float(g0.mean()), 3),
                "Churned_Mean": round(float(g1.mean()), 3),
                "Retained_Median": round(float(g0.median()), 3),
                "Churned_Median": round(float(g1.median()), 3),
                "Pearson_Corr_with_Churn": round(
                    float(df[[col, TARGET_COL]].corr().iloc[0, 1]), 4
                ),
                "MannWhitney_p": float(p_val),
            }
        )
    res = pd.DataFrame(rows).sort_values("MannWhitney_p")
    return res.reset_index(drop=True)


def compute_categorical_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run Chi-square tests and Cramer's V for categorical and binary features."""
    rows = []
    for col in CATEGORICAL_COLS + BINARY_COLS + ORDINAL_COLS:
        ct = pd.crosstab(df[col], df[TARGET_COL])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        cramers = _cramers_v(ct)
        churn_rates = df.groupby(col)[TARGET_COL].mean()
        rows.append(
            {
                "Feature": col,
                "Levels": int(df[col].nunique()),
                "Chi2": round(float(chi2), 2),
                "p_value": float(p_val),
                "Cramers_V": round(cramers, 4),
                "Highest_Churn_Group": str(churn_rates.idxmax()),
                "Highest_Churn_Rate": round(float(churn_rates.max()), 4),
                "Lowest_Churn_Group": str(churn_rates.idxmin()),
                "Lowest_Churn_Rate": round(float(churn_rates.min()), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("Cramers_V", ascending=False).reset_index(drop=True)


def compute_missingness_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate whether missingness itself is associated with customer churn."""
    rows = []
    for col in MISSING_PRONE_COLS:
        is_miss = df[col].isna().astype(int)
        miss_count = int(is_miss.sum())
        miss_churn = float(df.loc[is_miss == 1, TARGET_COL].mean())
        obs_churn = float(df.loc[is_miss == 0, TARGET_COL].mean())
        ct = pd.crosstab(is_miss, df[TARGET_COL])
        chi2, p_val, _, _ = stats.chi2_contingency(ct)
        rows.append(
            {
                "Feature": col,
                "Missing_Count": miss_count,
                "Missing_Pct": round(100.0 * miss_count / len(df), 2),
                "Churn_Rate_When_Missing": round(miss_churn, 4),
                "Churn_Rate_When_Present": round(obs_churn, 4),
                "Chi2_p_value": float(p_val),
            }
        )
    return pd.DataFrame(rows).sort_values("Chi2_p_value").reset_index(drop=True)


def plot_churn_and_missingness(
    df: pd.DataFrame, miss_df: pd.DataFrame, out_path: Path
) -> None:
    """Plot class imbalance and informative missingness patterns."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel A: Target Class Imbalance
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["Retained (0)", "Churned (1)"]
    colors = [PALETTE[0], PALETTE[1]]
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.55, edgecolor="black")
    total = len(df)
    for bar, cnt in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 70,
            f"{cnt:,}\n({cnt / total * 100:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    axes[0].set_title("Target Class Distribution (Deduplicated Dataset)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Customers")
    axes[0].set_ylim(0, counts.max() * 1.18)

    # Panel B: Missingness vs Churn Rate
    m_sorted = miss_df.sort_values("Churn_Rate_When_Missing", ascending=True)
    y_pos = np.arange(len(m_sorted))
    h = 0.35
    axes[1].barh(
        y_pos - h / 2,
        m_sorted["Churn_Rate_When_Present"] * 100,
        height=h,
        label="Value Present",
        color=PALETTE[0],
        alpha=0.85,
    )
    axes[1].barh(
        y_pos + h / 2,
        m_sorted["Churn_Rate_When_Missing"] * 100,
        height=h,
        label="Value Missing",
        color=PALETTE[1],
        alpha=0.9,
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(
        [f"{r['Feature']} ({r['Missing_Pct']:.1f}%)" for _, r in m_sorted.iterrows()]
    )
    axes[1].set_xlabel("Churn Rate (%)")
    axes[1].set_title("Informative Missingness: Churn Rate by Missing Status", fontsize=12, fontweight="bold")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_numerical_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """Plot distributions of key numeric features split by churn."""
    features = [
        ("Tenure", "Tenure (Months)"),
        ("DaySinceLastOrder", "Days Since Last Order"),
        ("CashbackAmount", "Average Cashback Amount"),
        ("WarehouseToHome", "Warehouse to Home Distance (Capped at 99.5% for view)"),
        ("OrderCount", "Monthly Order Count"),
        ("SatisfactionScore", "Customer Satisfaction Score (1-5)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()

    plot_df = df.copy()
    plot_df["ChurnLabel"] = plot_df[TARGET_COL].map({0: "Retained", 1: "Churned"})

    for ax, (col, title) in zip(axes, features):
        sub = plot_df[[col, "ChurnLabel"]].dropna()
        if col == "WarehouseToHome":
            cap = sub[col].quantile(0.995)
            sub[col] = sub[col].clip(upper=cap)
        if col == "SatisfactionScore":
            ct = pd.crosstab(sub[col], sub["ChurnLabel"], normalize="index") * 100
            ct[["Retained", "Churned"]].plot(
                kind="bar", stacked=True, color=[PALETTE[0], PALETTE[1]], ax=ax, edgecolor="black"
            )
            ax.set_ylabel("Share of Customers (%)")
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=0)
        else:
            sns.boxplot(
                data=sub,
                x="ChurnLabel",
                y=col,
                hue="ChurnLabel",
                palette={"Retained": PALETTE[0], "Churned": PALETTE[1]},
                legend=False,
                ax=ax,
                width=0.5,
                fliersize=2.5,
            )
            ax.set_xlabel("")
        ax.set_title(title, fontsize=11, fontweight="bold")

    fig.suptitle("Key Behavioral & Numeric Drivers by Churn Status", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_categorical_churn_rates(df: pd.DataFrame, out_path: Path) -> None:
    """Plot churn rates across major categorical and behavioral dimensions."""
    cols = [
        ("Complain", "Complaint Raised Last Month (0=No, 1=Yes)"),
        ("MaritalStatus", "Marital Status"),
        ("PreferredOrderCat", "Preferred Order Category"),
        ("PreferredPaymentMode", "Preferred Payment Mode"),
        ("PreferredLoginDevice", "Preferred Login Device"),
        ("CityTier", "City Tier"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    overall_churn = df[TARGET_COL].mean() * 100

    for ax, (col, title) in zip(axes, cols):
        summary = (
            df.groupby(col)[TARGET_COL]
            .agg(["mean", "count"])
            .sort_values("mean", ascending=True)
        )
        y_labels = [f"{idx} (n={int(row['count'])})" for idx, row in summary.iterrows()]
        rates = summary["mean"] * 100
        bar_colors = [PALETTE[1] if r > overall_churn else PALETTE[0] for r in rates]
        bars = ax.barh(y_labels, rates, color=bar_colors, edgecolor="black", alpha=0.88)
        ax.axvline(overall_churn, color="black", linestyle="--", linewidth=1.1, label=f"Avg: {overall_churn:.1f}%")
        for bar, r in zip(bars, rates):
            ax.text(r + 0.6, bar.get_y() + bar.get_height() / 2, f"{r:.1f}%", va="center", fontsize=9)
        ax.set_xlim(0, max(rates.max() * 1.22, overall_churn + 5))
        ax.set_xlabel("Churn Rate (%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Churn Rate Across Customer Segments (Dashed Line = Overall Average)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Plot Pearson correlation heatmap across numeric features and Churn."""
    num_df = df.drop(columns=[ID_COL]).select_dtypes(include=[np.number])
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.6,
        vmax=0.6,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Numerical Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    df: pd.DataFrame | None = None, vis_dir: Path = VIS_DIR
) -> Dict[str, Any]:
    """Execute full statistical EDA and save all EDA charts."""
    vis_dir.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = pd.read_csv(CLEANED_DATA_PATH)

    num_tests = compute_numerical_tests(df)
    cat_tests = compute_categorical_tests(df)
    miss_tests = compute_missingness_tests(df)

    plot_churn_and_missingness(
        df, miss_tests, vis_dir / "01_churn_distribution_and_missingness.png"
    )
    plot_numerical_distributions(
        df, vis_dir / "02_numerical_distributions_by_churn.png"
    )
    plot_categorical_churn_rates(
        df, vis_dir / "03_categorical_churn_rates.png"
    )
    plot_correlation_heatmap(
        df, vis_dir / "04_correlation_heatmap.png"
    )

    return {
        "numerical_tests": num_tests,
        "categorical_tests": cat_tests,
        "missingness_tests": miss_tests,
    }


if __name__ == "__main__":
    results = run_eda()
    print("=== Numerical Tests ===")
    print(results["numerical_tests"].to_string(index=False))
    print("\n=== Categorical Tests ===")
    print(results["categorical_tests"].to_string(index=False))
    print("\n=== Missingness Tests ===")
    print(results["missingness_tests"].to_string(index=False))
