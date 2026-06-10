"""
Exploratory Data Analysis & Statistical Insights
Generates charts and business metrics exported as PNG for the notebook/report.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings
import os

warnings.filterwarnings("ignore")

DATA_DIR = "../data"
OUT_DIR  = "../docs"
os.makedirs(OUT_DIR, exist_ok=True)

PALETTE = ["#1a1a2e", "#16213e", "#0f3460", "#e94560",
           "#533483", "#2b9348", "#aacc00", "#f4a261"]

plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.facecolor":   "#fafafa",
})


def load_data():
    txn    = pd.read_csv(f"{DATA_DIR}/transactions_clean.csv", parse_dates=["date"])
    cust   = pd.read_csv(f"{DATA_DIR}/customers_features.csv")
    cat    = pd.read_csv(f"{DATA_DIR}/category_summary.csv")
    region = pd.read_csv(f"{DATA_DIR}/regional_summary.csv")
    return txn, cust, cat, region


# ── 1. Revenue Trend ───────────────────────────────────────────────────────────
def plot_revenue_trend(txn):
    monthly = txn.groupby(["year", "month"]).agg(
        revenue=("revenue", "sum"),
        orders=("transaction_id", "count"),
    ).reset_index()
    monthly["period"] = pd.to_datetime(
        monthly["year"].astype(str) + "-" + monthly["month"].astype(str).str.zfill(2)
    )
    monthly.sort_values("period", inplace=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax1.fill_between(monthly["period"], monthly["revenue"], alpha=0.3, color=PALETTE[3])
    ax1.plot(monthly["period"], monthly["revenue"], color=PALETTE[3], lw=2.5)
    ax1.set_ylabel("Monthly Revenue ($)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.set_title("Monthly Revenue & Order Volume (2022–2024)", fontsize=14, fontweight="bold")

    ax2.bar(monthly["period"], monthly["orders"], color=PALETTE[2], alpha=0.8, width=20)
    ax2.set_ylabel("Orders")
    ax2.set_xlabel("Month")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/01_revenue_trend.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 01_revenue_trend.png")


# ── 2. Category Performance ────────────────────────────────────────────────────
def plot_category_performance(txn):
    cat_perf = txn.groupby("category").agg(
        revenue       = ("revenue", "sum"),
        profit        = ("profit",  "sum"),
        orders        = ("transaction_id", "count"),
        avg_margin    = ("profit_margin", "mean"),
    ).sort_values("revenue", ascending=False).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Revenue bars
    bars = axes[0].barh(cat_perf["category"], cat_perf["revenue"],
                        color=PALETTE[:len(cat_perf)])
    axes[0].set_xlabel("Total Revenue ($)")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    axes[0].set_title("Revenue by Category", fontweight="bold")
    for bar, val in zip(bars, cat_perf["revenue"]):
        axes[0].text(bar.get_width() * 1.01, bar.get_y() + bar.get_height()/2,
                     f"${val/1e6:.1f}M", va="center", fontsize=9)

    # Bubble: revenue vs margin vs orders
    scatter = axes[1].scatter(
        cat_perf["avg_margin"], cat_perf["revenue"],
        s=cat_perf["orders"] / 5,
        c=range(len(cat_perf)), cmap="viridis", alpha=0.8, edgecolors="white", lw=1.5
    )
    for _, row in cat_perf.iterrows():
        axes[1].annotate(row["category"].split()[0], (row["avg_margin"], row["revenue"]),
                         fontsize=8, ha="center")
    axes[1].set_xlabel("Avg Profit Margin (%)")
    axes[1].set_ylabel("Total Revenue ($)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    axes[1].set_title("Revenue vs Margin (bubble = order volume)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/02_category_performance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 02_category_performance.png")


# ── 3. RFM Segment Analysis ────────────────────────────────────────────────────
def plot_rfm_analysis(cust):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    seg_order  = ["Champions", "Loyal", "Potential", "At-Risk"]
    seg_colors = [PALETTE[1], PALETTE[2], PALETTE[7], PALETTE[3]]

    seg_counts = cust["rfm_segment"].value_counts().reindex(seg_order)
    axes[0].pie(seg_counts, labels=seg_order, colors=seg_colors,
                autopct="%1.1f%%", startangle=140, pctdistance=0.8)
    axes[0].set_title("Customer Segments by RFM", fontweight="bold")

    seg_monetary = cust.groupby("rfm_segment")["monetary"].mean().reindex(seg_order)
    axes[1].bar(seg_order, seg_monetary, color=seg_colors)
    axes[1].set_ylabel("Avg Monetary Value ($)")
    axes[1].set_title("Avg Revenue per Segment", fontweight="bold")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    seg_freq = cust.groupby("rfm_segment")["frequency"].mean().reindex(seg_order)
    axes[2].bar(seg_order, seg_freq, color=seg_colors)
    axes[2].set_ylabel("Avg Purchase Frequency")
    axes[2].set_title("Avg Purchase Frequency per Segment", fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/03_rfm_segments.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 03_rfm_segments.png")


# ── 4. Regional Heatmap ────────────────────────────────────────────────────────
def plot_regional_heatmap(txn):
    pivot = txn.groupby(["region", "month"])["revenue"].sum().unstack()

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(pivot, annot=True, fmt=",.0f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Revenue ($)"})
    ax.set_title("Regional Revenue Heatmap by Month", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Region")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/04_regional_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 04_regional_heatmap.png")


# ── 5. Seasonal Decomposition ──────────────────────────────────────────────────
def plot_seasonal_decomposition(txn):
    daily = txn.resample("W", on="date")["revenue"].sum()
    decomp = seasonal_decompose(daily, model="additive", period=52)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10))
    components = [
        (daily,            "Observed",  PALETTE[0]),
        (decomp.trend,     "Trend",     PALETTE[2]),
        (decomp.seasonal,  "Seasonal",  PALETTE[3]),
        (decomp.resid,     "Residual",  PALETTE[6]),
    ]
    for ax, (series, label, color) in zip(axes, components):
        ax.plot(series, color=color, lw=1.5)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].set_title("Weekly Revenue — Seasonal Decomposition", fontsize=13, fontweight="bold")
    axes[-1].set_xlabel("Date")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/05_seasonal_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 05_seasonal_decomposition.png")


# ── 6. Channel & Discount Analysis ────────────────────────────────────────────
def plot_channel_discount(txn):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ch = txn.groupby("channel")["revenue"].sum().sort_values(ascending=True)
    axes[0].barh(ch.index, ch.values, color=PALETTE[:4])
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    axes[0].set_title("Revenue by Sales Channel", fontweight="bold")

    disc_bins = pd.cut(txn["discount_pct"], bins=[0, 1, 5, 10, 15, 21], right=False,
                       labels=["0%", "1-5%", "5-10%", "10-15%", "15-20%"])
    disc_rev  = txn.groupby(disc_bins, observed=True)["revenue"].sum()
    axes[1].bar(disc_rev.index.astype(str), disc_rev.values, color=PALETTE[2:7])
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    axes[1].set_xlabel("Discount Band")
    axes[1].set_ylabel("Total Revenue ($)")
    axes[1].set_title("Revenue by Discount Band", fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/06_channel_discount.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 06_channel_discount.png")


# ── Business KPIs ──────────────────────────────────────────────────────────────
def compute_kpis(txn, cust):
    total_revenue = txn["revenue"].sum()
    total_profit  = txn["profit"].sum()
    kpis = {
        "Total Revenue":        f"${total_revenue:,.0f}",
        "Total Profit":         f"${total_profit:,.0f}",
        "Overall Profit Margin": f"{total_profit/total_revenue*100:.1f}%",
        "Total Transactions":   f"{len(txn):,}",
        "Unique Customers":     f"{txn['customer_id'].nunique():,}",
        "Avg Order Value":      f"${txn['revenue'].mean():.2f}",
        "Avg Items per Order":  f"{txn['quantity'].mean():.1f}",
        "Top Category":         txn.groupby('category')['revenue'].sum().idxmax(),
        "Top Region":           txn.groupby('region')['revenue'].sum().idxmax(),
        "Top Channel":          txn.groupby('channel')['revenue'].sum().idxmax(),
        "YoY Growth (22→23)":   f"{(txn[txn.year==2023]['revenue'].sum() / txn[txn.year==2022]['revenue'].sum() - 1)*100:.1f}%",
        "YoY Growth (23→24)":   f"{(txn[txn.year==2024]['revenue'].sum() / txn[txn.year==2023]['revenue'].sum() - 1)*100:.1f}%",
        "Champion Customers":   f"{(cust['rfm_segment']=='Champions').sum():,}",
        "At-Risk Customers":    f"{(cust['rfm_segment']=='At-Risk').sum():,}",
    }
    return kpis


if __name__ == "__main__":
    print("=" * 50)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 50)
    txn, cust, cat, region = load_data()

    print("\nGenerating charts …")
    plot_revenue_trend(txn)
    plot_category_performance(txn)
    plot_rfm_analysis(cust)
    plot_regional_heatmap(txn)
    plot_seasonal_decomposition(txn)
    plot_channel_discount(txn)

    print("\n── Business KPIs ──────────────────────────────")
    kpis = compute_kpis(txn, cust)
    for k, v in kpis.items():
        print(f"  {k:<30} {v}")
    print("\n✓ EDA complete.")
