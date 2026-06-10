"""
Unit Tests — Sales Analytics Pipeline
Run: python -m pytest tests/ -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))
from data_pipeline import clean_transactions, build_customer_features, quality_report

DATA_DIR = os.path.join(os.path.dirname(__file__), "../data")


@pytest.fixture
def raw_txn():
    return pd.read_csv(f"{DATA_DIR}/transactions.csv", parse_dates=["date"])

@pytest.fixture
def raw_cust():
    return pd.read_csv(f"{DATA_DIR}/customers.csv", parse_dates=["join_date"])

@pytest.fixture
def clean_txn(raw_txn):
    return clean_transactions(raw_txn)


# ── Schema Tests ───────────────────────────────────────────────────────────────
class TestSchema:
    def test_transactions_columns(self, raw_txn):
        required = {"transaction_id","date","customer_id","product_id",
                    "category","region","revenue","profit","quantity"}
        assert required.issubset(set(raw_txn.columns))

    def test_customers_columns(self, raw_cust):
        required = {"customer_id","region","segment"}
        assert required.issubset(set(raw_cust.columns))

    def test_no_empty_dataframes(self, raw_txn, raw_cust):
        assert len(raw_txn) > 0
        assert len(raw_cust) > 0


# ── Cleaning Tests ─────────────────────────────────────────────────────────────
class TestCleaning:
    def test_no_negative_revenue(self, clean_txn):
        assert (clean_txn["revenue"] > 0).all()

    def test_no_negative_quantity(self, clean_txn):
        assert (clean_txn["quantity"] > 0).all()

    def test_no_duplicate_transactions(self, clean_txn):
        assert clean_txn["transaction_id"].duplicated().sum() == 0

    def test_feature_engineering_columns(self, clean_txn):
        for col in ["week","day_of_week","is_holiday_season","profit_margin","revenue_band"]:
            assert col in clean_txn.columns, f"Missing column: {col}"

    def test_profit_margin_range(self, clean_txn):
        # Profit margin should be within -100% to 200% for realistic retail
        assert clean_txn["profit_margin"].between(-100, 200).all()

    def test_holiday_season_binary(self, clean_txn):
        assert set(clean_txn["is_holiday_season"].unique()).issubset({0, 1})


# ── RFM Tests ──────────────────────────────────────────────────────────────────
class TestRFM:
    def test_rfm_segments_exist(self, clean_txn, raw_cust):
        cust_feat = build_customer_features(clean_txn, raw_cust)
        valid_segments = {"Champions","Loyal","Potential","At-Risk"}
        actual = set(cust_feat["rfm_segment"].dropna().unique())
        assert actual.issubset(valid_segments)

    def test_rfm_scores_range(self, clean_txn, raw_cust):
        cust_feat = build_customer_features(clean_txn, raw_cust)
        assert cust_feat["rfm_score"].between(3, 15).all()

    def test_recency_positive(self, clean_txn, raw_cust):
        cust_feat = build_customer_features(clean_txn, raw_cust)
        assert (cust_feat["recency"] >= 0).all()

    def test_frequency_positive(self, clean_txn, raw_cust):
        cust_feat = build_customer_features(clean_txn, raw_cust)
        assert (cust_feat["frequency"] > 0).all()


# ── Quality Report Tests ───────────────────────────────────────────────────────
class TestQualityReport:
    def test_report_structure(self, raw_txn):
        report = quality_report(raw_txn, "test")
        for key in ["dataset","rows","columns","missing_cells","missing_pct","duplicates"]:
            assert key in report

    def test_zero_missing_generated_data(self, raw_txn):
        report = quality_report(raw_txn, "test")
        assert report["missing_pct"] == 0.0

    def test_row_count_positive(self, raw_txn):
        report = quality_report(raw_txn, "test")
        assert report["rows"] > 0


# ── Business Logic Tests ───────────────────────────────────────────────────────
class TestBusinessLogic:
    def test_revenue_greater_than_profit(self, clean_txn):
        # Revenue should always be >= profit (cost can't be negative in retail)
        assert (clean_txn["revenue"] >= clean_txn["profit"]).all()

    def test_valid_regions(self, clean_txn):
        valid = {"North","South","East","West","Central"}
        assert set(clean_txn["region"].unique()).issubset(valid)

    def test_valid_channels(self, clean_txn):
        valid = {"Online","In-Store","Mobile App","Catalog"}
        assert set(clean_txn["channel"].unique()).issubset(valid)

    def test_valid_segments(self, clean_txn):
        valid = {"Premium","Regular","Budget"}
        assert set(clean_txn["segment"].unique()).issubset(valid)

    def test_year_range(self, clean_txn):
        assert set(clean_txn["year"].unique()).issubset({2022, 2023, 2024})

    def test_month_range(self, clean_txn):
        assert clean_txn["month"].between(1, 12).all()
