import numpy as np
import pytest

from forecast import (HoltWinters, LinearTrendSeasonal, MovingAverage, NaiveForecast, SeasonalNaive,
                      SimpleExponentialSmoothing, backtest, compare, make_daily_sales, mae, mase, smape)


@pytest.fixture(scope="module")
def series():
    return make_daily_sales(400)["sales"].to_numpy()


def test_baselines_shapes():
    y = np.arange(30, dtype=float)
    assert NaiveForecast().fit(y).predict(3).tolist() == [29, 29, 29]
    assert SeasonalNaive(7).fit(y).predict(8).tolist() == [23, 24, 25, 26, 27, 28, 29, 23]
    assert MovingAverage(3).fit(y).predict(2).tolist() == [28, 28]


def test_ses_on_constant_series():
    y = np.full(50, 10.0)
    assert np.allclose(SimpleExponentialSmoothing().fit(y).predict(5), 10)


def test_holt_winters_recovers_pure_seasonal_trend():
    t = np.arange(140)
    y = 50 + 0.5 * t + np.tile([0, 5, 10, 5, 0, -5, -15], 20)
    hw = HoltWinters(7).fit(y)
    future_t = np.arange(140, 154)
    truth = 50 + 0.5 * future_t + np.tile([0, 5, 10, 5, 0, -5, -15], 2)
    assert mae(truth, hw.predict(14)) < 2.0
    lo, mid, hi = hw.predict_interval(14)
    assert np.all(lo <= mid) and np.all(mid <= hi)


def test_linear_trend_seasonal_exact():
    t = np.arange(70)
    y = 3 + 2 * t + np.tile([0, 1, 2, 3, 4, 5, 6], 10)
    pred = LinearTrendSeasonal(7).fit(y).predict(7)
    truth = 3 + 2 * np.arange(70, 77) + np.arange(7)
    assert np.allclose(pred, truth)


def test_holt_winters_beats_naive(series):
    board = compare({"naive": NaiveForecast(), "hw": HoltWinters(7)}, series, horizon=14, n_folds=4)
    scores = dict(zip(board["model"], board["mase"]))
    assert scores["hw"] < scores["naive"]


def test_backtest_folds(series):
    bt = backtest(SeasonalNaive(7), series, horizon=7, n_folds=5)
    assert len(bt) == 5 and (bt["mae"] >= 0).all()


def test_metrics():
    assert smape([100, 200], [110, 180]) == pytest.approx((2 * 10 / 210 + 2 * 20 / 380) / 2 * 100)
    assert mase([2, 4], [2, 4], [1, 2, 3, 4], m=1) == 0


def test_errors_on_short_series():
    with pytest.raises(ValueError):
        HoltWinters(7).fit(np.arange(10))
