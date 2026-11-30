"""
Customer Churn Raw Dataset Generator
Generates 10,500+ customer records with intentional:
  - ~5% missing values across key numeric/categorical columns
  - ~250 duplicate rows
  - ~1.5% realistic outliers in charges, usage, and support tickets
Saved to: data/customer_churn_raw.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 101
rng = np.random.default_rng(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def generate_raw_churn_data(n_customers: int = 10500) -> pd.DataFrame:
    """Simulate SaaS/Telecom customer records with realistic churn drivers and data quality issues."""
    customer_ids = [f"CHRN-{100001 + i}" for i in range(n_customers)]
    age = rng.integers(19, 75, size=n_customers).astype(float)
    gender = rng.choice(["Female", "Male", "Non-Binary"], size=n_customers, p=[0.48, 0.49, 0.03])
    region = rng.choice(["North", "South", "East", "West"], size=n_customers, p=[0.28, 0.24, 0.26, 0.22])

    contract_type = rng.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        size=n_customers,
        p=[0.54, 0.26, 0.20],
    )
    service_tier = rng.choice(
        ["Basic", "Standard", "Premium"],
        size=n_customers,
        p=[0.35, 0.42, 0.23],
    )

    # Tenure depends on contract type
    tenure_months = np.where(
        contract_type == "Month-to-Month",
        rng.integers(1, 36, size=n_customers),
        np.where(
            contract_type == "One Year",
            rng.integers(6, 56, size=n_customers),
            rng.integers(12, 73, size=n_customers),
        ),
    ).astype(float)

    # Monthly charges driven by service tier + noise
    tier_base = np.where(
        service_tier == "Basic",
        32.0,
        np.where(service_tier == "Standard", 64.0, 98.0),
    )
    monthly_charges = np.round(tier_base + rng.normal(0, 11.5, size=n_customers), 2)
    monthly_charges = np.clip(monthly_charges, 18.0, 145.0)

    # Usage & login frequency
    monthly_usage_hours = np.round(
        np.clip(
            rng.normal(28, 12, size=n_customers)
            + np.where(service_tier == "Premium", 10, 0),
            2.0,
            85.0,
        ),
        1,
    )
    login_frequency_30d = np.clip(
        rng.poisson(lam=14, size=n_customers)
        + np.where(service_tier == "Premium", 4, 0),
        0,
        30,
    ).astype(float)

    # Support tickets: higher for dissatisfied / short-tenure / month-to-month
    ticket_lam = (
        1.1
        + np.where(contract_type == "Month-to-Month", 1.1, 0.0)
        + np.where(monthly_charges > 85, 0.7, 0.0)
    )
    support_tickets = rng.poisson(lam=ticket_lam).astype(float)

    # Logistic churn probability driven by tenure, contract, charges, tickets, usage
    logit = (
        -1.35
        + np.where(contract_type == "Month-to-Month", 1.35, np.where(contract_type == "One Year", 0.25, -0.75))
        - 0.038 * tenure_months
        + 0.018 * (monthly_charges - 60.0)
        + 0.42 * support_tickets
        - 0.025 * monthly_usage_hours
        + rng.normal(0, 0.35, size=n_customers)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_customers) < churn_prob).astype(int)

    total_charges = np.round(monthly_charges * tenure_months * rng.uniform(0.95, 1.03, size=n_customers), 2)

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": age,
            "gender": gender,
            "region": region,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "service_tier": service_tier,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "monthly_usage_hours": monthly_usage_hours,
            "login_frequency_30d": login_frequency_30d,
            "churn": churn,
        }
    )

    # 1. Inject ~1.5% realistic outliers
    outlier_idx_mc = rng.choice(n_customers, size=int(n_customers * 0.012), replace=False)
    df.loc[outlier_idx_mc, "monthly_charges"] = np.round(rng.uniform(220.0, 480.0, size=len(outlier_idx_mc)), 2)

    outlier_idx_usage = rng.choice(n_customers, size=int(n_customers * 0.010), replace=False)
    df.loc[outlier_idx_usage, "monthly_usage_hours"] = np.round(rng.uniform(135.0, 240.0, size=len(outlier_idx_usage)), 1)

    outlier_idx_tix = rng.choice(n_customers, size=int(n_customers * 0.008), replace=False)
    df.loc[outlier_idx_tix, "support_tickets"] = rng.integers(14, 28, size=len(outlier_idx_tix)).astype(float)

    # 2. Inject ~5% missing values across multiple columns
    cols_with_nulls = [
        "age",
        "service_tier",
        "monthly_charges",
        "total_charges",
        "support_tickets",
        "monthly_usage_hours",
        "login_frequency_30d",
    ]
    for col in cols_with_nulls:
        null_mask = rng.random(n_customers) < 0.05
        df.loc[null_mask, col] = np.nan

    # 3. Inject ~250 duplicate rows
    dup_sample = df.sample(n=250, random_state=SEED)
    df_raw = pd.concat([df, dup_sample], ignore_index=True)
    df_raw = df_raw.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    return df_raw


def main() -> None:
    df_raw = generate_raw_churn_data(n_customers=10500)
    out_path = DATA_DIR / "customer_churn_raw.csv"
    df_raw.to_csv(out_path, index=False)
    print(f"Generated raw dataset: {len(df_raw):,} rows, {df_raw.shape[1]} columns -> {out_path}")
    print("Missing value counts:\n", df_raw.isna().sum()[df_raw.isna().sum() > 0])
    print("Exact duplicate rows:", df_raw.duplicated().sum())


if __name__ == "__main__":
    main()
