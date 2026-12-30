import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ngboost.evaluation import (
    calculate_calib_error,
    calculate_concordance_dead_only,
    calculate_concordance_naive,
    calibration_regression,
    calibration_time_to_event,
    plot_calibration_curve,
    plot_pit_histogram,
)


class PerfectRegressionForecast:
    def __init__(self, shape):
        self.shape = shape

    def ppf(self, p):
        return np.full(self.shape, p)


class PerfectSurvivalForecast:
    def __init__(self, scale):
        self.scale = scale

    def cdf(self, t):
        return np.clip(np.asarray(t) / self.scale, 0.0, 1.0)


def test_calibration_regression_perfect_forecast():
    y = np.linspace(0.0, 1.0, 1000)
    predicted, observed, slope, intercept = calibration_regression(
        PerfectRegressionForecast(y.shape), y, bins=11
    )

    assert predicted.shape == (11,)
    assert observed.shape == (11,)
    np.testing.assert_allclose(predicted, observed, atol=0.01)
    assert abs(slope - 1.0) < 0.05
    assert abs(intercept) < 0.05
    assert calculate_calib_error(predicted, observed) < 1e-4


def test_calibration_time_to_event_returns_curve():
    t = np.linspace(1.0, 10.0, 50)
    e = np.ones(50, dtype=bool)
    predicted, observed, slope, intercept = calibration_time_to_event(
        PerfectSurvivalForecast(10.0), t, e
    )

    assert predicted.shape == (11,)
    assert observed.shape == (11,)
    assert np.isfinite(slope)
    assert np.isfinite(intercept)
    assert calculate_calib_error(predicted, observed) >= 0.0


def test_plotting_helpers_accept_calibration_curve():
    predicted = np.linspace(0.0, 1.0, 11)
    observed = predicted.copy()
    plot_calibration_curve(predicted, observed)
    plot_pit_histogram(predicted, observed)
    assert plt.gcf().axes
    plt.close("all")


def test_concordance_helpers():
    preds = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    e = np.array([True, True, True, True])
    assert calculate_concordance_naive(preds, y, e) == 1.0
    assert calculate_concordance_dead_only(preds, y, e) == 1.0

