import numpy as np
import pytest

from ngboost.evaluation import (
    calculate_concordance_dead_only,
    calculate_concordance_naive,
)


@pytest.mark.parametrize(
    "preds, times, events, expected",
    [
        # without tied times
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1, 1, 1], 1.0),
        ([3.0, 2.0, 1.0], [1.0, 2.0, 3.0], [1, 1, 1], 0.0),
        ([2.0, 2.0, 2.0], [1.0, 2.0, 3.0], [1, 1, 1], 0.5),
        # the first case is censored before the other events
        ([9.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0, 1, 1], 1.0),
        # two events at the same time have no order to predict
        ([1.0, 1.1, 2.0], [1.0, 1.0, 2.0], [1, 1, 1], 1.0),
        ([1.0, 1.0, 2.0], [1.0, 1.0, 2.0], [1, 1, 1], 1.0),
        # a case censored at the time of an event outlives that event
        ([1.0, 2.0], [1.0, 1.0], [1, 0], 1.0),
        ([1.0, 2.0], [1.0, 1.0], [0, 1], 0.0),
    ],
)
def test_concordance_known_answers(preds, times, events, expected):
    result = calculate_concordance_naive(
        np.array(preds), np.array(times), np.array(events)
    )
    assert result == pytest.approx(expected)


def test_concordance_dead_only_ignores_censored():
    preds, times = np.array([9.0, 1.0, 1.1, 2.0]), np.array([1.0, 1.0, 1.0, 2.0])
    events = np.array([0, 1, 1, 1])
    assert calculate_concordance_dead_only(preds, times, events) == pytest.approx(1.0)
