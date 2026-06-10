"""
Data Cleaning & Transformation Pipeline
Handles missing values, outliers, feature engineering, and data quality checks.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "../data"
OUT_DIR  = "../data"


# ── Loaders ────────────────────────────────────────────────────────────────────
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    txn  = pd.read_csv(f"{DATA_DIR}/transactions.csv", parse_dates=["date"])
    cust = pd.read_csv(f"{DATA_DIR}/customers.csv", parse_dates=["join_date"])
    prod = pd.read_csv(f"{DATA_DIR}/products.csv")
    return txn, cust, prod


# ── Quality Report ─────────────────────────────────────────────────────────────
def quality_report(df: pd.DataFrame, name: str) -> dict:
    report = {
        "dataset":       name,
        "rows":          len(df),
        "columns":       len(df.columns),
        "missing_cells": int(df.isnull().sum().sum()),
        "missing_pct":   round(df.isnull().sum().sum() / df.size * 100, 2),
        "duplicates":    int(df.duplicated().sum()),
        "dtypes":        df.dtypes.astype(str).to_dict(),
    }
    return report


# ── Clean Transactions ─────────────────────────────────────────────────────────
def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop exact duplicates
    before = len(df)
    df.drop_duplicates(subset="transaction_id", inplace=True)
    print(f"  Dropped {before - len(df)} duplicate transactions")

    # Remove negative revenue / profit (data entry errors)
    df = df[(df["revenue"] > 0) & (df["quantity"] > 0)]

    # Cap outliers using IQR on revenue
    Q1, Q3  = df["revenue"].quantile([0.01, 0.99])
    iqr     = Q3 - Q1
    df      = df[(df["revenue"] >= Q1 - 1.5 * iqr) & (df["revenue"] <= Q3 + 1.5 * iqr)]
    print(f"  After outlier removal: {len(df):,} rows")

    # Feature engineering
    df["date"]          = pd.to_datetime(df["date"])
    df["week"]          = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_week"]   = df["date"].dt.day_name()
    df["is_holiday_season"] = df["month"].isin([11, 12]).astype(int)
    df["profit_margin"] = (df["profit"] / df["revenue"] * 100).round(2)
    df["revenue_band"]  = pd.cut(
        df["revenue"],
        bins=[0, 50, 200, 500, 5000],
        labels=["Low", "Medium", "High", "Premium"],
    )

    return df


# ── Customer Features ──────────────────────────────────────────────────────────
def build_customer_features(txn: pd.DataFrame, cust: pd.DataFrame) -> pd.DataFrame:
    snapshot = txn["date"].max()

    rfm = txn.groupby("customer_id").agg(
        recency   = ("date",     lambda x: (snapshot - x.max()).days),
        frequency = ("transaction_id", "count"),
        monetary  = ("revenue",  "sum"),
    ).reset_index()

    rfm["r_score"] = pd.qcut(rfm["recency"],   5, labels=[5,4,3,2,1]).astype(int)
    rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"],  5, labels=[1,2,3,4,5]).astype(int)
    rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

    rfm["rfm_segment"] = pd.cut(
        rfm["rfm_score"],
        bins=[2, 6, 9, 12, 15],
        labels=["At-Risk", "Potential", "Loyal", "Champions"],
    )

    merged = cust.merge(rfm, on="customer_id", how="left")
    merged["customer_tenure_days"] = (snapshot - merged["join_date"]).dt.days
    return merged


# ── Category Summary ───────────────────────────────────────────────────────────
def build_category_summary(txn: pd.DataFrame) -> pd.DataFrame:
    return txn.groupby(["category", "year", "quarter"]).agg(
        total_revenue  = ("revenue",         "sum"),
        total_profit   = ("profit",          "sum"),
        total_orders   = ("transaction_id",  "count"),
        avg_order_val  = ("revenue",         "mean"),
        avg_margin_pct = ("profit_margin",   "mean"),
    ).round(2).reset_index()


# ── Regional Summary ───────────────────────────────────────────────────────────
def build_regional_summary(txn: pd.DataFrame) -> pd.DataFrame:
    return txn.groupby(["region", "year", "month"]).agg(
        revenue = ("revenue", "sum"),
        profit  = ("profit",  "sum"),
        orders  = ("transaction_id", "count"),
    ).round(2).reset_index()


# ── Main ───────────────────────────────────────────────────────────────────────
def run_pipeline():
    print("=" * 55)
    print("  DATA CLEANING & TRANSFORMATION PIPELINE")
    print("=" * 55)

    txn, cust, prod = load_raw()
    print(f"\n[1/5] Loaded raw data")
    for name, df in [("Transactions", txn), ("Customers", cust), ("Products", prod)]:
        r = quality_report(df, name)
        print(f"      {name}: {r['rows']:,} rows, {r['missing_pct']}% missing, {r['duplicates']} dups")

    print("\n[2/5] Cleaning transactions …")
    txn_clean = clean_transactions(txn)

    print("\n[3/5] Building customer RFM features …")
    cust_features = build_customer_features(txn_clean, cust)
    print(f"      RFM segments: {cust_features['rfm_segment'].value_counts().to_dict()}")

    print("\n[4/5] Building category & regional summaries …")
    cat_summary    = build_category_summary(txn_clean)
    region_summary = build_regional_summary(txn_clean)

    print("\n[5/5] Saving cleaned data …")
    txn_clean.to_csv(f"{OUT_DIR}/transactions_clean.csv", index=False)
    cust_features.to_csv(f"{OUT_DIR}/customers_features.csv", index=False)
    cat_summary.to_csv(f"{OUT_DIR}/category_summary.csv", index=False)
    region_summary.to_csv(f"{OUT_DIR}/regional_summary.csv", index=False)

    print("\n✓ Pipeline complete. Files saved to /data/")
    return txn_clean, cust_features, cat_summary, region_summary


if __name__ == "__main__":
    run_pipeline()
