# Forecasting From Scratch

![tests](https://github.com/KingsleyTechie/forecasting-from-scratch/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Time series forecasting models built from first principles with NumPy, plus an honest evaluation framework (rolling origin backtests and MASE) that most tutorials skip.

Before you reach for Prophet, ARIMA or a neural network, you should know whether your fancy model beats a seasonal naive forecast. This repository shows you how to check.

## Models

| Model | Idea |
|---|---|
| `NaiveForecast` | tomorrow equals today |
| `SeasonalNaive` | next Monday equals last Monday |
| `MovingAverage` | average of the last N points |
| `SimpleExponentialSmoothing` | weighted average with auto tuned alpha |
| `LinearTrendSeasonal` | least squares on time plus seasonal dummies |
| `HoltWinters` | level, trend and seasonality with optional damping and prediction intervals |

All models share `fit(y)` and `predict(h)`.

## Metrics

MAE, RMSE, MAPE, sMAPE and **MASE** (mean absolute scaled error). MASE compares the error with that of an in sample seasonal naive forecast, so it works across series of any scale. Lower is better.

## Quick start

```bash
git clone https://github.com/KingsleyTechie/forecasting-from-scratch.git
cd forecasting-from-scratch
pip install -r requirements.txt
python examples/sales_forecast.py
```

Output:

```
Rolling backtest (6 folds, 14 day horizon), lower is better:

                model    mae   rmse  smape  mase
         holt_winters 16.601 20.013  5.290 1.140
       seasonal_naive 19.988 24.149  6.407 1.371
     moving_average_7 24.430 28.987  7.807 1.678
                  ses 25.461 29.977  8.136 1.748
                naive 26.250 32.885  8.583 1.806
linear_trend_seasonal 29.690 32.562  9.417 2.043
```

It also saves `forecast.png` with a 30 day forecast and a 95 percent interval.

Use your own CSV:

```bash
python examples/sales_forecast.py my_sales.csv date revenue
```

## Python API

```python
from forecast import HoltWinters, SeasonalNaive, compare, make_daily_sales

y = make_daily_sales()["sales"].to_numpy()

model = HoltWinters(season_length=7).fit(y)
low, mean, high = model.predict_interval(30)

print(compare({"seasonal_naive": SeasonalNaive(7), "holt_winters": HoltWinters(7)}, y))
```

## Why rolling backtests

A single train and test split can flatter a model by luck. Rolling origin evaluation trains on data up to a cutoff, forecasts the next horizon, moves the cutoff forward and repeats. The average across folds is far more reliable.

## Tests

```bash
pip install pytest
pytest -q
```

## License

MIT. Stars and pull requests (ARIMA, Croston for intermittent demand, Theta method) are very welcome.
