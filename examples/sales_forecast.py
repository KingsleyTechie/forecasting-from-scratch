"""Compare every model with rolling backtests and plot a 30 day forecast.

    python examples/sales_forecast.py               uses synthetic data
    python examples/sales_forecast.py my.csv date sales
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from forecast import (HoltWinters, LinearTrendSeasonal, MovingAverage, NaiveForecast,  # noqa: E402
                      SeasonalNaive, SimpleExponentialSmoothing, compare, make_daily_sales)

if len(sys.argv) == 4:
    df = pd.read_csv(sys.argv[1], parse_dates=[sys.argv[2]]).rename(columns={sys.argv[2]: "date", sys.argv[3]: "sales"})
else:
    df = make_daily_sales()

y = df["sales"].to_numpy()
models = {
    "naive": NaiveForecast(),
    "seasonal_naive": SeasonalNaive(7),
    "moving_average_7": MovingAverage(7),
    "ses": SimpleExponentialSmoothing(),
    "linear_trend_seasonal": LinearTrendSeasonal(7),
    "holt_winters": HoltWinters(7),
}
board = compare(models, y, horizon=14, n_folds=6)
print("Rolling backtest (6 folds, 14 day horizon), lower is better:\n")
print(board.to_string(index=False))

best = board.iloc[0]["model"]
hw = HoltWinters(7).fit(y)
lo, mean, hi = hw.predict_interval(30)
future = pd.date_range(df["date"].iloc[-1] + pd.Timedelta(days=1), periods=30)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df["date"].iloc[-120:], y[-120:], label="history", color="#334155")
ax.plot(future, mean, label="Holt Winters forecast", color="#2563eb")
ax.fill_between(future, lo, hi, color="#2563eb", alpha=0.15, label="95% interval")
ax.set_title(f"30 day sales forecast (best backtest model: {best})")
ax.legend()
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig("forecast.png", dpi=120)
print("\nSaved forecast.png")
