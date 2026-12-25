# pylint: disable=redefined-outer-name,wrong-import-position
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib import pyplot as plt

from ngboost.evaluation import (
    calculate_calib_error,
    calibration_regression,
    calibration_time_to_event,
    plot_calibration_curve,
    plot_pit_histogram,
)


class UniformForecast:
    """A forecast whose quantiles are a scaled uniform distribution.

    With ``scale=1`` and outcomes on a uniform grid it is perfectly
    calibrated: the ``p`` quantile is ``p``, so a fraction ``p`` of the
    outcomes fall below it. Halving the scale halves every quantile, so
    only a fraction ``p / 2`` of outcomes fall below the ``p`` quantile.
    """

    def __init__(self, size, scale=1.0):
        self.size = size
        self.scale = scale

    def ppf(self, pctle):
        return np.full(self.size, pctle * self.scale)

    def cdf(self, times):
        return np.asarray(times, dtype=float) / self.scale


@pytest.fixture
def uniform_outcomes():
    # Midpoints of 1000 equal bins on (0, 1): exactly uniform.
    return (np.arange(1000) + 0.5) / 1000


def test_calibration_regression_perfectly_calibrated(uniform_outcomes):
    pctles, observed, slope, intercept = calibration_regression(
        UniformForecast(len(uniform_outcomes)), uniform_outcomes
    )
    np.testing.assert_allclose(observed, pctles, atol=0.002)
    assert slope == pytest.approx(1.0, abs=0.01)
    assert intercept == pytest.approx(0.0, abs=0.01)
    assert calculate_calib_error(pctles, observed) < 1e-5


def test_calibration_regression_quantiles_too_low(uniform_outcomes):
    pctles, observed, slope, intercept = calibration_regression(
        UniformForecast(len(uniform_outcomes), scale=0.5), uniform_outcomes
    )
    np.testing.assert_allclose(observed, pctles / 2, atol=0.002)
    assert slope == pytest.approx(0.5, abs=0.01)
    assert intercept == pytest.approx(0.0, abs=0.01)


def test_calibration_regression_respects_bins_and_eps(uniform_outcomes):
    pctles, observed, _, _ = calibration_regression(
        UniformForecast(len(uniform_outcomes)),
        uniform_outcomes,
        bins=5,
        eps=0.1,
    )
    np.testing.assert_allclose(pctles, [0.1, 0.3, 0.5, 0.7, 0.9])
    np.testing.assert_allclose(observed, pctles, atol=0.002)


def test_calibration_time_to_event_perfectly_calibrated(uniform_outcomes):
    events = np.ones(len(uniform_outcomes))
    preds, obs, slope, intercept = calibration_time_to_event(
        UniformForecast(len(uniform_outcomes)), uniform_outcomes, events
    )
    assert len(preds) == len(obs) == 11
    np.testing.assert_allclose(obs, np.linspace(0, 1, 11), atol=0.01)
    assert slope == pytest.approx(1.0, abs=0.01)
    assert intercept == pytest.approx(0.0, abs=0.01)


def test_calculate_calib_error_known_values():
    predicted = np.array([0.0, 0.5, 1.0])
    assert calculate_calib_error(predicted, predicted) == 0.0
    # ((0.1)^2 + (0.1)^2 + (0.1)^2) / 3
    observed = np.array([0.1, 0.4, 0.9])
    assert calculate_calib_error(predicted, observed) == pytest.approx(0.01)


def test_plot_pit_histogram():
    predicted = np.linspace(0, 1, 11)
    try:
        plot_pit_histogram(predicted, predicted)
        ax = plt.gca()
        assert ax.get_xlabel() == "Probability Integral Transform"
        assert ax.get_ylabel() == "Density"
        assert ax.get_title() == "PIT Histogram"
        # One bar per bin; for a uniform PIT each bar rises by one bin width.
        heights = [patch.get_height() for patch in ax.patches]
        np.testing.assert_allclose(heights, np.full(10, 0.1))
    finally:
        plt.close("all")


def test_plot_calibration_curve():
    predicted = np.linspace(0, 1, 11)
    # Slope/intercept away from 1/0: an intercept of exactly 0 can
    # render as "-0.00" on some platforms.
    observed = 0.8 * predicted + 0.1
    try:
        plot_calibration_curve(predicted, observed)
        ax = plt.gca()
        assert ax.get_xlabel() == "Predicted CDF"
        assert ax.get_ylabel() == "Observed CDF"
        assert ax.get_title() == "Calibration Plot"
        labels = [line.get_label() for line in ax.get_lines()]
        assert "Slope: 0.80, Intercept: 0.10" in labels
    finally:
        plt.close("all")
