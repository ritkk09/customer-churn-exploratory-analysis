"""
Customer Churn Exploratory Data Analysis & Preprocessing Pipeline
Steps:
  1. Load data/customer_churn_raw.csv
  2. Audit & clean data (deduplication, median/mode imputation, IQR outlier capping)
  3. Save data/customer_churn_cleaned.csv
  4. Compute univariate, bivariate, and multivariate statistics
  5. Export four 300-dpi visualizations to images/
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", palette="muted")


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load raw churn CSV and return DataFrame."""
    df = pd.read_csv(path)
    print(f"[LOAD] Raw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, impute missing values, and cap outliers via IQR."""
    df = df_raw.copy()

    # 1. Deduplicate
    n_dups = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    # Also ensure unique customer_id if any partial duplicates exist
    df = df.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)
    print(f"[CLEAN] Removed {n_dups:,} duplicate rows -> {len(df):,} unique customers")

    # 2. Missing value imputation (median for numeric, mode for categorical)
    numeric_cols = [
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "support_tickets",
        "monthly_usage_hours",
        "login_frequency_30d",
    ]
    cat_cols = ["gender", "region", "contract_type", "service_tier"]

    missing_before = int(df.isna().sum().sum())
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in cat_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    print(f"[CLEAN] Imputed {missing_before:,} missing values (median/mode)")

    # 3. Outlier treatment using IQR method on skewed continuous/count metrics
    iqr_cols = ["monthly_charges", "monthly_usage_hours", "support_tickets"]
    total_capped = 0
    for col in iqr_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = max(0.0, q1 - 1.5 * iqr)
        upper = q3 + 1.5 * iqr
        outliers_mask = (df[col] < lower) | (df[col] > upper)
        total_capped += int(outliers_mask.sum())
        df[col] = df[col].clip(lower=lower, upper=upper)

    print(f"[CLEAN] Capped {total_capped:,} IQR outlier values across {iqr_cols}")

    # Enforce integer types where appropriate
    df["age"] = df["age"].round().astype(int)
    df["tenure_months"] = df["tenure_months"].round().astype(int)
    df["support_tickets"] = df["support_tickets"].round().astype(int)
    df["login_frequency_30d"] = df["login_frequency_30d"].round().astype(int)
    df["churn"] = df["churn"].astype(int)

    # Feature engineering for EDA
    df["churn_label"] = df["churn"].map({0: "Retained", 1: "Churned"})
    df["tenure_group"] = pd.cut(
        df["tenure_months"],
        bins=[0, 12, 24, 48, 120],
        labels=["0-12 Mo", "13-24 Mo", "25-48 Mo", "49+ Mo"],
    )
    return df


def print_statistical_summary(df: pd.DataFrame) -> None:
    """Print key univariate and bivariate churn statistics."""
    churn_rate = df["churn"].mean() * 100
    print(f"\n[STATS] Overall Churn Rate: {churn_rate:.2f}% ({df['churn'].sum():,} / {len(df):,})")

    print("\n[STATS] Churn Rate by Contract Type:")
    print((df.groupby("contract_type")["churn"].agg(["count", "mean"])
           .assign(churn_pct=lambda x: (x["mean"] * 100).round(2))))

    print("\n[STATS] Churn Rate by Tenure Group:")
    print((df.groupby("tenure_group", observed=False)["churn"].agg(["count", "mean"])
           .assign(churn_pct=lambda x: (x["mean"] * 100).round(2))))

    print("\n[STATS] Mean Metrics by Churn Status:")
    cols = ["tenure_months", "monthly_charges", "support_tickets", "monthly_usage_hours", "login_frequency_30d"]
    print(df.groupby("churn_label")[cols].mean().round(2))


def generate_visualizations(df: pd.DataFrame) -> None:
    """Create and save four 300-dpi analytical charts to images/."""
    # 1. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 7))
    num_cols = [
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "support_tickets",
        "monthly_usage_hours",
        "login_frequency_30d",
        "churn",
    ]
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Customer Churn Drivers)", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "correlation_heatmap.png", dpi=300)
    plt.close(fig)

    # 2. Churn by Tenure & Contract Type
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    contract_churn = (
        df.groupby("contract_type")["churn"]
        .mean()
        .mul(100)
        .reindex(["Month-to-Month", "One Year", "Two Year"])
    )
    sns.barplot(
        x=contract_churn.index,
        y=contract_churn.values,
        hue=contract_churn.index,
        palette=["#e11d48", "#f59e0b", "#10b981"],
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Churn Rate by Contract Type (%)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Contract Type")
    axes[0].set_ylabel("Churn Rate (%)")
    for p in axes[0].patches:
        axes[0].annotate(
            f"{p.get_height():.1f}%",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    tenure_contract = (
        df.groupby(["tenure_group", "contract_type"], observed=False)["churn"]
        .mean()
        .mul(100)
        .reset_index()
    )
    sns.barplot(
        data=tenure_contract,
        x="tenure_group",
        y="churn",
        hue="contract_type",
        hue_order=["Month-to-Month", "One Year", "Two Year"],
        palette="Set2",
        ax=axes[1],
    )
    axes[1].set_title("Churn Rate by Tenure Bucket & Contract", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Customer Tenure")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].legend(title="Contract")
    fig.suptitle("Tenure & Contract Structure Are Primary Churn Predictors", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "churn_by_tenure_and_contract.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Monthly Charges Distribution by Churn
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.kdeplot(
        data=df,
        x="monthly_charges",
        hue="churn_label",
        fill=True,
        common_norm=False,
        alpha=0.45,
        palette={"Retained": "#2563eb", "Churned": "#dc2626"},
        ax=ax,
    )
    ax.axvline(df.loc[df["churn"] == 0, "monthly_charges"].mean(), color="#1d4ed8", linestyle="--", label="Retained Mean")
    ax.axvline(df.loc[df["churn"] == 1, "monthly_charges"].mean(), color="#b91c1c", linestyle="--", label="Churned Mean")
    ax.set_title("Monthly Charges Distribution: Retained vs. Churned Customers", fontsize=14, fontweight="bold")
    ax.set_xlabel("Monthly Charges ($)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG_DIR / "monthly_charges_distribution.png", dpi=300)
    plt.close(fig)

    # 4. Support Tickets vs Churn
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ticket_summary = (
        df.groupby("support_tickets")["churn"]
        .agg(["count", "mean"])
        .reset_index()
    )
    ticket_summary["churn_pct"] = ticket_summary["mean"] * 100
    sns.barplot(
        data=ticket_summary,
        x="support_tickets",
        y="churn_pct",
        hue="support_tickets",
        palette="Reds",
        legend=False,
        ax=ax,
    )
    ax.set_title("Churn Rate Escalation by Support Ticket Volume", fontsize=14, fontweight="bold")
    ax.set_xlabel("Support Tickets Logged")
    ax.set_ylabel("Churn Rate (%)")
    for p in ax.patches:
        ax.annotate(
            f"{p.get_height():.1f}%",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(IMG_DIR / "support_tickets_vs_churn.png", dpi=300)
    plt.close(fig)

    print(f"[PLOTS] Saved 4 high-resolution (300 dpi) PNG charts to {IMG_DIR}")


def main() -> None:
    df_raw = load_raw_data(DATA_DIR / "customer_churn_raw.csv")
    df_clean = clean_data(df_raw)
    clean_path = DATA_DIR / "customer_churn_cleaned.csv"
    df_clean.to_csv(clean_path, index=False)
    print(f"[SAVE] Saved cleaned dataset to {clean_path}")
    print_statistical_summary(df_clean)
    generate_visualizations(df_clean)


if __name__ == "__main__":
    main()
