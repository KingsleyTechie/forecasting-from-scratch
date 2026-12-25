"""Metrics and rolling origin backtesting."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def mape(y, yhat):
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    mask = y != 0
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100)


def smape(y, yhat):
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    denom = np.abs(y) + np.abs(yhat)
    mask = denom != 0
    return float(np.mean(2 * np.abs(y[mask] - yhat[mask]) / denom[mask]) * 100)


def mase(y, yhat, y_train, m=1):
    y_train = np.asarray(y_train, dtype=float)
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return float(mae(y, yhat) / scale)


def backtest(model, y, horizon=14, n_folds=5, step=None, season_length=7):
    """Rolling origin evaluation. Returns per fold metrics as a DataFrame."""
    y = np.asarray(y, dtype=float)
    step = step or horizon
    rows = []
    for k in range(n_folds, 0, -1):
        cutoff = len(y) - k * step - (horizon - step)
        if cutoff <= 2 * season_length:
            continue
        train, test = y[:cutoff], y[cutoff:cutoff + horizon]
        m = copy.deepcopy(model).fit(train)
        pred = m.predict(len(test))
        rows.append({"cutoff": cutoff, "mae": mae(test, pred), "rmse": rmse(test, pred),
                     "smape": smape(test, pred), "mase": mase(test, pred, train, season_length)})
    return pd.DataFrame(rows)


def compare(models: dict, y, horizon=14, n_folds=5, season_length=7):
    results = []
    for name, model in models.items():
        bt = backtest(model, y, horizon, n_folds, season_length=season_length)
        results.append({"model": name, **bt.drop(columns="cutoff").mean().round(3).to_dict()})
    return pd.DataFrame(results).sort_values("mase").reset_index(drop=True)
