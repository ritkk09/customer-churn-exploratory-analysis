# Customer Churn & Trend Exploratory Data Analysis (EDA)

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning-150458?logo=pandas&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-300%20DPI%20Visuals-4C72B0)
![Jupyter](https://img.shields.io/badge/Jupyter-Executed%20Notebook-F37626?logo=jupyter&logoColor=white)

## Executive Summary & Business Problem
Subscription businesses lose recurring revenue when early-tenure or high-friction customers cancel before reaching long-term retention milestones. This project implements a modular **data auditing, cleaning, and exploratory statistical analysis** pipeline on **10,750 raw customer records** (`10,500` unique customers after deduplication) to quantify churn drivers across contract structure, tenure, billing tiers, and support ticket volume.

---

## System Architecture
Raw customer records pass through an automated preprocessing pipeline (`eda_analysis.py`) that handles deduplication, median/mode imputation, and `1.5 × IQR` outlier capping before feeding statistical tests and 300-DPI visualizations inside `Customer_Churn_EDA.ipynb`.

![Project Architecture](images/architecture_diagram.png)

---

## Key Findings & Data Insights
*(Verified directly from `data/customer_churn_cleaned.csv`)*

| Analytical Dimension | Metric / Segment | Observed Churn Rate |
|---|---|---|
| **Overall Baseline** | `10,500` unique customers (`2,680` churned) | **`25.52%`** |
| **Contract Type** | `Month-to-Month` vs. `One Year` vs. `Two Year` | **`40.95%`** vs. `10.98%` vs. `3.15%` |
| **Customer Tenure** | `0–12 Mo` vs. `13–24 Mo` vs. `25–48 Mo` vs. `49+ Mo` | **`43.56%`** vs. `31.17%` vs. `17.38%` vs. `2.85%` |
| **Support Friction** | `3+ Support Tickets` vs. `< 3 Support Tickets` | **`46.58%`** vs. `17.00%` |

- **Data Quality Remediation:** Removed **250 exact duplicates**, imputed **3,686 missing values** (median for numeric, mode for categorical), and capped **425 extreme outliers** via the `1.5 × IQR` rule.
- **Primary Churn Drivers:** `Month-to-Month` contracts carry **13x** the churn risk of `Two Year` contracts (`40.95%` vs. `3.15%`), while customers in their first year (`0–12 Mo`) churn at **`43.56%`**.
- **Actionable Retention Strategy:** Target `Month-to-Month` users at months `3–6` with annual-plan migration incentives, and trigger proactive Customer Success intervention whenever an account logs **3+ support tickets**.

---

## Visualizations & Statistical Exploration

### 1. Feature Correlation Matrix
![Correlation Heatmap](images/correlation_heatmap.png)
*Figure 1: Lower-triangle Pearson correlation heatmap highlighting negative correlation between `tenure_months` and `churn`, and positive correlation with `support_tickets` and `monthly_charges`.*

### 2. Churn Rate by Contract Type & Tenure Bucket
![Churn by Tenure and Contract](images/churn_by_tenure_and_contract.png)
*Figure 2: `Month-to-Month` contracts and `0–12 Mo` tenure cohorts represent the highest-risk attrition segments.*

### 3. Monthly Charges Distribution (Retained vs. Churned)
![Monthly Charges Distribution](images/monthly_charges_distribution.png)
*Figure 3: Kernel density comparison showing churned customers skewing toward higher monthly billing tiers.*

### 4. Support Ticket Escalation vs. Churn Rate
![Support Tickets vs Churn](images/support_tickets_vs_churn.png)
*Figure 4: Churn rate escalates sharply from `17.00%` (<3 tickets) to `46.58%` (3+ tickets).*

---

## Repository Structure
```text
02_Customer_Churn_Exploratory_Analysis/
├── data/
│   ├── customer_churn_raw.csv          # 10,750 raw rows (with nulls, dups, outliers)
│   └── customer_churn_cleaned.csv      # 10,500 cleaned, analysis-ready rows
├── images/
│   ├── architecture_diagram.png        # 4-stage EDA pipeline diagram (300 DPI)
│   ├── correlation_heatmap.png         # Feature correlation matrix
│   ├── churn_by_tenure_and_contract.png# Contract & tenure cohort churn breakdown
│   ├── monthly_charges_distribution.png# KDE distribution by churn status
│   └── support_tickets_vs_churn.png    # Support ticket escalation chart
├── generate_churn_data.py              # Raw dataset generator
├── eda_analysis.py                     # Modular cleaning & 300-DPI chart pipeline
├── Customer_Churn_EDA.ipynb            # Fully executed Jupyter Notebook with outputs
└── README.md
```

---

## How to Run Locally
```bash
# 1. Install dependencies
pip install pandas numpy matplotlib seaborn jupyter nbconvert

# 2. Generate raw dataset (with intentional nulls, duplicates, outliers)
python generate_churn_data.py

# 3. Run data cleaning & export 300-DPI charts
python eda_analysis.py

# 4. Execute Jupyter Notebook end-to-end
python -m jupyter nbconvert --to notebook --execute --inplace Customer_Churn_EDA.ipynb
```
