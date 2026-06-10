"""
Sales Forecasting Module
Implements ARIMA time-series forecasting with confidence intervals.
Exports forecast plot and CSV results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = "../data"
OUT_DIR  = "../docs"


def load_time_series():
    txn = pd.read_csv(f"{DATA_DIR}/transactions_clean.csv", parse_dates=["date"])
    weekly = txn.resample("W", on="date")["revenue"].sum()
    weekly.index.freq = "W"
    return weekly


def adf_test(series):
    result = adfuller(series.dropna())
    return {
        "adf_statistic": round(result[0], 4),
        "p_value":       round(result[1], 4),
        "is_stationary": result[1] < 0.05,
    }


def train_sarima(series, order=(1,1,1), seasonal_order=(1,1,1,52)):
    train = series[:-12]
    test  = series[-12:]

    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)

    # In-sample metrics on test window
    pred = fitted.get_forecast(steps=12)
    pred_mean = pred.predicted_mean
    mae  = mean_absolute_error(test, pred_mean)
    rmse = np.sqrt(mean_squared_error(test, pred_mean))
    mape = (np.abs((test.values - pred_mean.values) / test.values) * 100).mean()

    return fitted, train, test, pred_mean, {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def make_forecast(fitted_model, series, horizon=24):
    """Forecast `horizon` weeks ahead."""
    full_model = SARIMAX(
        series,
        order=(1,1,1),
        seasonal_order=(1,1,1,52),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).filter(fitted_model.params)

    forecast = full_model.get_forecast(steps=horizon)
    return forecast.predicted_mean, forecast.conf_int(alpha=0.05)


def plot_forecast(series, train, test, pred_mean, forecast_mean, conf_int, metrics):
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))

    # ── Top: full history + backtest
    ax = axes[0]
    ax.plot(train, label="Training data", color="#0f3460", lw=1.5)
    ax.plot(test,  label="Actual (holdout)",  color="#2b9348", lw=2, linestyle="--")
    ax.plot(pred_mean, label="SARIMA backtest", color="#e94560", lw=2)
    ax.fill_between(pred_mean.index,
                    pred_mean * 0.90, pred_mean * 1.10,
                    alpha=0.15, color="#e94560", label="±10% band")
    ax.set_title(f"SARIMA Backtest  |  MAE=${metrics['MAE']:,.0f}  RMSE=${metrics['RMSE']:,.0f}  MAPE={metrics['MAPE']:.1f}%",
                 fontsize=12, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # ── Bottom: 24-week forecast
    ax2 = axes[1]
    ax2.plot(series, label="Historical Revenue", color="#0f3460", lw=1.5)
    ax2.plot(forecast_mean, label="24-Week Forecast", color="#e94560", lw=2.5)
    ax2.fill_between(conf_int.index,
                     conf_int.iloc[:, 0], conf_int.iloc[:, 1],
                     alpha=0.2, color="#e94560", label="95% CI")
    ax2.axvline(series.index[-1], color="gray", linestyle=":", lw=1.5, label="Forecast start")
    ax2.set_title("24-Week Revenue Forecast", fontsize=12, fontweight="bold")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax2.set_xlabel("Date")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.2)

    fig.suptitle("Sales Forecasting — SARIMA Model", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/07_sales_forecast.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 07_sales_forecast.png")


def save_forecast_csv(forecast_mean, conf_int):
    df = pd.DataFrame({
        "week":        forecast_mean.index,
        "forecast":    forecast_mean.values.round(2),
        "lower_95ci":  conf_int.iloc[:, 0].values.round(2),
        "upper_95ci":  conf_int.iloc[:, 1].values.round(2),
    })
    df.to_csv(f"{DATA_DIR}/revenue_forecast.csv", index=False)
    print("  ✓ revenue_forecast.csv saved")
    return df


if __name__ == "__main__":
    print("=" * 50)
    print("  SALES FORECASTING — SARIMA")
    print("=" * 50)

    series = load_time_series()
    print(f"\nTime series: {len(series)} weekly observations ({series.index[0].date()} → {series.index[-1].date()})")

    adf = adf_test(series)
    print(f"ADF test  p={adf['p_value']}  {'✓ Stationary' if adf['is_stationary'] else '⚠ Non-stationary'}")

    print("\nFitting SARIMA(1,1,1)(1,1,1,52) …")
    fitted, train, test, pred_mean, metrics = train_sarima(series)
    print(f"  MAE={metrics['MAE']:,.0f}  RMSE={metrics['RMSE']:,.0f}  MAPE={metrics['MAPE']:.1f}%")

    print("\nGenerating 24-week forecast …")
    forecast_mean, conf_int = make_forecast(fitted, series, horizon=24)

    plot_forecast(series, train, test, pred_mean, forecast_mean, conf_int, metrics)
    fc_df = save_forecast_csv(forecast_mean, conf_int)

    print(f"\n24-week forecast range: ${forecast_mean.min():,.0f} – ${forecast_mean.max():,.0f}")
    print("\n✓ Forecasting complete.")
