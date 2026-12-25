"""Forecasting models implemented with NumPy only.

Every model follows the same interface:
    model.fit(y)            y is a 1D array of past observations
    model.predict(h)        returns the next h values
"""

from __future__ import annotations

import numpy as np


class NaiveForecast:
    """Tomorrow equals today."""

    def fit(self, y):
        self.last_ = float(np.asarray(y, dtype=float)[-1])
        return self

    def predict(self, h):
        return np.full(h, self.last_)


class SeasonalNaive:
    """Next period equals the same period last season."""

    def __init__(self, season_length=7):
        self.m = season_length

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        if len(y) < self.m:
            raise ValueError("series shorter than one season")
        self.last_season_ = y[-self.m:]
        return self

    def predict(self, h):
        reps = int(np.ceil(h / self.m))
        return np.tile(self.last_season_, reps)[:h]


class MovingAverage:
    def __init__(self, window=7):
        self.window = window

    def fit(self, y):
        self.level_ = float(np.mean(np.asarray(y, dtype=float)[-self.window:]))
        return self

    def predict(self, h):
        return np.full(h, self.level_)


class SimpleExponentialSmoothing:
    def __init__(self, alpha=None):
        self.alpha = alpha

    @staticmethod
    def _sse(y, alpha):
        level, sse = y[0], 0.0
        for t in range(1, len(y)):
            sse += (y[t] - level) ** 2
            level = alpha * y[t] + (1 - alpha) * level
        return sse, level

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        if self.alpha is None:
            grid = np.linspace(0.01, 0.99, 50)
            self.alpha_ = float(grid[np.argmin([self._sse(y, a)[0] for a in grid])])
        else:
            self.alpha_ = self.alpha
        _, self.level_ = self._sse(y, self.alpha_)
        return self

    def predict(self, h):
        return np.full(h, self.level_)


class HoltWinters:
    """Additive Holt Winters (level, trend and seasonality).

    Smoothing parameters are chosen by a coarse grid search that minimises
    one step ahead squared error on the training data.
    """

    def __init__(self, season_length=7, alpha=None, beta=None, gamma=None, damped=False, phi=0.98):
        self.m = season_length
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.damped = damped
        self.phi = phi if damped else 1.0

    def _init_components(self, y):
        m = self.m
        level = y[:m].mean()
        trend = (y[m:2 * m].mean() - y[:m].mean()) / m if len(y) >= 2 * m else 0.0
        season = y[:m] - level
        return level, trend, season.copy()

    def _run(self, y, alpha, beta, gamma):
        m, phi = self.m, self.phi
        level, trend, season = self._init_components(y)
        sse = 0.0
        fitted = np.empty(len(y))
        for t in range(len(y)):
            s = season[t % m]
            forecast = level + phi * trend + s
            fitted[t] = forecast
            err = y[t] - forecast
            sse += err * err
            new_level = alpha * (y[t] - s) + (1 - alpha) * (level + phi * trend)
            trend = beta * (new_level - level) + (1 - beta) * phi * trend
            season[t % m] = gamma * (y[t] - new_level) + (1 - gamma) * s
            level = new_level
        return sse, level, trend, season, fitted

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        if len(y) < 2 * self.m:
            raise ValueError("need at least two full seasons of data")
        grid = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
        alphas = [self.alpha] if self.alpha is not None else grid
        betas = [self.beta] if self.beta is not None else [0.01, 0.05, 0.1, 0.2]
        gammas = [self.gamma] if self.gamma is not None else [0.05, 0.1, 0.2, 0.4]
        best = None
        for a in alphas:
            for b in betas:
                for g in gammas:
                    result = self._run(y, a, b, g)
                    if best is None or result[0] < best[0][0]:
                        best = (result, (a, b, g))
        (sse, self.level_, self.trend_, self.season_, self.fitted_), params = best
        self.alpha_, self.beta_, self.gamma_ = params
        self.n_ = len(y)
        self.residual_std_ = float(np.std(y - self.fitted_))
        return self

    def predict(self, h):
        steps = np.arange(1, h + 1)
        if self.damped:
            trend_mult = np.cumsum(self.phi ** steps)
        else:
            trend_mult = steps
        season_idx = (self.n_ + steps - 1) % self.m
        return self.level_ + trend_mult * self.trend_ + self.season_[season_idx]

    def predict_interval(self, h, z=1.96):
        mean = self.predict(h)
        width = z * self.residual_std_ * np.sqrt(np.arange(1, h + 1))
        return mean - width, mean, mean + width


class LinearTrendSeasonal:
    """Regression on time index plus seasonal dummies, solved with least squares."""

    def __init__(self, season_length=7):
        self.m = season_length

    def _design(self, t):
        X = [np.ones(len(t)), t]
        for k in range(1, self.m):
            X.append((t % self.m == k).astype(float))
        return np.column_stack(X)

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        t = np.arange(len(y), dtype=float)
        self.coef_, *_ = np.linalg.lstsq(self._design(t), y, rcond=None)
        self.n_ = len(y)
        return self

    def predict(self, h):
        t = np.arange(self.n_, self.n_ + h, dtype=float)
        return self._design(t) @ self.coef_


MODELS = {
    "naive": NaiveForecast,
    "seasonal_naive": SeasonalNaive,
    "moving_average": MovingAverage,
    "ses": SimpleExponentialSmoothing,
    "holt_winters": HoltWinters,
    "linear_trend_seasonal": LinearTrendSeasonal,
}
