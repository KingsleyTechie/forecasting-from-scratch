"""Synthetic daily sales with trend, weekly and yearly seasonality, holidays and noise."""

import numpy as np
import pandas as pd


def make_daily_sales(days=730, seed=3, start="2024-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    t = np.arange(days)
    trend = 200 + 0.15 * t
    weekly = np.array([-10, -15, -5, 0, 25, 45, 20])[dates.dayofweek]
    yearly = 30 * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365.25)
    december = np.where(dates.month == 12, 40 + 3 * np.clip(dates.day - 10, 0, None), 0)
    noise = rng.normal(0, 12, days)
    sales = np.maximum(trend + weekly + yearly + december + noise, 0).round()
    return pd.DataFrame({"date": dates, "sales": sales})
