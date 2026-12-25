"""Time series forecasting from first principles."""

from .data import make_daily_sales
from .evaluate import backtest, compare, mae, mape, mase, rmse, smape
from .models import (MODELS, HoltWinters, LinearTrendSeasonal, MovingAverage, NaiveForecast,
                     SeasonalNaive, SimpleExponentialSmoothing)

__all__ = [
    "make_daily_sales", "backtest", "compare", "mae", "mape", "mase", "rmse", "smape", "MODELS",
    "HoltWinters", "LinearTrendSeasonal", "MovingAverage", "NaiveForecast", "SeasonalNaive",
    "SimpleExponentialSmoothing",
]
__version__ = "1.0.0"
