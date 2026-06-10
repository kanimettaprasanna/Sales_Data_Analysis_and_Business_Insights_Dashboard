# 📊 Sales Data Analysis & Business Insights Dashboard

> End-to-end retail analytics pipeline — data cleaning, EDA, RFM segmentation, SARIMA forecasting, and an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red) ![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎯 Project Overview

A complete data analytics project on a **synthetic retail dataset** (50,000 transactions · 2,000 customers · 500 products · 3 years). Demonstrates the full analyst workflow from raw data to deployed interactive dashboard.

### Key Skills Demonstrated
| Area | Tools / Methods |
|------|----------------|
| Data Engineering | Pandas, NumPy, custom ETL pipeline |
| Statistical Analysis | Descriptive stats, outlier detection, IQR, ADF test |
| Customer Analytics | RFM segmentation, cohort analysis |
| Time-Series Forecasting | SARIMA(1,1,1)(1,1,1,52), backtesting, MAE/RMSE/MAPE |
| Visualisation | Matplotlib, Seaborn, Plotly, Streamlit |
| Business Insights | KPI design, revenue drivers, seasonal patterns |

---

## 🗂️ Project Structure

```
project1_sales_dashboard/
│
├── data/
│   ├── generate_data.py          # Synthetic dataset generator
│   ├── transactions.csv          # Raw transactions (50K rows)
│   ├── customers.csv             # Customer master
│   ├── products.csv              # Product catalogue
│   ├── transactions_clean.csv    # Cleaned + feature-engineered
│   ├── customers_features.csv    # RFM-enriched customer table
│   ├── category_summary.csv      # Category aggregates
│   ├── regional_summary.csv      # Regional aggregates
│   └── revenue_forecast.csv      # 24-week SARIMA forecast
│
├── src/
│   ├── data_pipeline.py          # Cleaning, transformation, RFM
│   ├── eda_analysis.py           # EDA charts + KPI computation
│   └── forecasting.py            # SARIMA model + forecast export
│
├── dashboard/
│   └── app.py                    # Streamlit multi-tab dashboard
│
├── docs/                         # Auto-generated chart PNGs
│   ├── 01_revenue_trend.png
│   ├── 02_category_performance.png
│   ├── 03_rfm_segments.png
│   ├── 04_regional_heatmap.png
│   ├── 05_seasonal_decomposition.png
│   ├── 06_channel_discount.png
│   └── 07_sales_forecast.png
│
├── tests/
│   └── test_pipeline.py          # Unit tests
│
├── requirements.txt
└── README.md
```

## 📊 Visualizations

### Revenue Trend

![Revenue Trend](docs/01_revenue_trend.png)

### Category Performance

![Category Performance](docs/02_category_performance.png)

### Customer RFM Segmentation

![RFM Segments](docs/03_rfm_segments.png)

### Regional Performance Heatmap

![Regional Heatmap](docs/04_regional_heatmap.png)

### Seasonal Decomposition

![Seasonal Decomposition](docs/05_seasonal_decomposition.png)

### Channel & Discount Analysis

![Channel Discount Analysis](docs/06_channel_discount.png)

### Revenue Forecast

![Revenue Forecast](docs/07_sales_forecast.png)


---

## 🚀 Quick Start

### 1. Clone & install
```bash
git clone https://github.com/YOUR_USERNAME/sales-analytics-dashboard.git
cd sales-analytics-dashboard
pip install -r requirements.txt
```

### 2. Generate data & run pipeline
```bash
python data/generate_data.py
python src/data_pipeline.py
python src/eda_analysis.py
python src/forecasting.py
```

### 3. Launch the dashboard
```bash
streamlit run dashboard/app.py
```
Open `http://localhost:8501` in your browser.

---

## 📈 Key Findings

| KPI | Value |
|-----|-------|
| Total Revenue (3 years) | $33.35M |
| Overall Profit Margin | 27.9% |
| Total Transactions | 49,989 |
| Top Category | Electronics |
| Top Sales Channel | Mobile App |
| YoY Growth (2023→2024) | +2.6% |
| Champion Customers | 260 (13%) |
| At-Risk Customers | 450 (22.5%) |

### Business Insights
1. **Seasonality**: November–December generate 40–60% above-average revenue; inventory should scale accordingly.
2. **Mobile App dominance**: Highest revenue channel — invest in UX improvements and push notifications.
3. **At-Risk segment**: 450 customers haven't purchased recently — a personalised win-back campaign targeting this segment could recover ~$2M.
4. **Electronics margin opportunity**: Highest revenue but mid-range margin; bundling accessories can increase margin by ~8%.
5. **Regional gap**: West leads; Central region shows consistent under-performance — regional promotions recommended.

---

## 🔮 Forecasting

SARIMA(1,1,1)(1,1,1,52) model trained on 156 weekly observations.

| Metric | Value |
|--------|-------|
| MAE | $58,350 |
| RMSE | $64,944 |
| MAPE | 23.2% |
| 24-Week Forecast Total | ~$5.1M |

---

## 🧪 Running Tests
```bash
python -m pytest tests/ -v
```

---

## 📚 Technologies
- **Python 3.11** · Pandas · NumPy · Scikit-learn
- **Statsmodels** — SARIMA forecasting
- **Plotly + Streamlit** — interactive dashboard
- **Matplotlib + Seaborn** — static charts

---

## 👤 Author
Built as part of a Data Analytics MSc application portfolio.
