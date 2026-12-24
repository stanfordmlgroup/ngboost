# pylint: disable=redefined-outer-name,wrong-import-position
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib import pyplot as plt

from ngboost.evaluation import (
    calculate_calib_error,
    calculate_concordance_dead_only,
    calculate_concordance_naive,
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


@pytest.mark.parametrize(
    "preds,expected",
    [
        ([1.0, 2.0, 3.0], 1.0),  # predictions rank outcomes perfectly
        ([3.0, 2.0, 1.0], 0.0),  # predictions rank outcomes backwards
        ([1.0, 1.0, 1.0], 0.5),  # every pair is tied
        ([1.0, 3.0, 2.0], 2 / 3),  # one of three pairs is discordant
    ],
)
def test_concordance_naive_uncensored(preds, expected):
    outcomes = np.array([1.0, 2.0, 3.0])
    events = np.array([1, 1, 1])
    result = calculate_concordance_naive(np.array(preds), outcomes, events)
    assert result == pytest.approx(expected)


def test_concordance_naive_censored_pairs():
    # Only pairs involving the uncensored first case can be compared:
    # its outcome (1) is below both censoring times (2 and 3), so both
    # pairs are comparable and concordant when predictions increase.
    outcomes = np.array([1.0, 2.0, 3.0])
    events = np.array([1, 0, 0])
    assert calculate_concordance_naive(
        np.array([1.0, 2.0, 3.0]), outcomes, events
    ) == pytest.approx(1.0)
    assert calculate_concordance_naive(
        np.array([3.0, 2.0, 1.0]), outcomes, events
    ) == pytest.approx(0.0)


def test_concordance_naive_incomparable_censored_pair_is_ignored():
    # The censored case (time 1) cannot be compared with either
    # uncensored case, whose outcomes are after it. Only the two
    # uncensored cases count, and they are discordant: the case with
    # the larger prediction (3) has the smaller outcome (2).
    preds = np.array([1.0, 2.0, 3.0])
    outcomes = np.array([1.0, 3.0, 2.0])
    events = np.array([0, 1, 1])
    assert calculate_concordance_naive(preds, outcomes, events) == pytest.approx(0.0)


def test_concordance_dead_only_ignores_censored_cases():
    # The censored case would be discordant, but dead-only concordance
    # drops it, leaving two concordant uncensored cases.
    preds = np.array([1.0, 2.0, 0.0])
    outcomes = np.array([1.0, 2.0, 3.0])
    events = np.array([1, 1, 0])
    assert calculate_concordance_dead_only(preds, outcomes, events) == pytest.approx(
        1.0
    )
    assert calculate_concordance_naive(preds, outcomes, events) < 1.0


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
    try:
        plot_calibration_curve(predicted, predicted)
        ax = plt.gca()
        assert ax.get_xlabel() == "Predicted CDF"
        assert ax.get_ylabel() == "Observed CDF"
        assert ax.get_title() == "Calibration Plot"
        labels = [line.get_label() for line in ax.get_lines()]
        assert "Slope: 1.00, Intercept: 0.00" in labels
    finally:
        plt.close("all")
