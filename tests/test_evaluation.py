import numpy as np
import pytest
from lifelines.utils import concordance_index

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


@pytest.mark.parametrize("decimals", [0, 1, 6])
def test_concordance_matches_lifelines(decimals):
    rng = np.random.default_rng(0)
    preds = rng.uniform(1, 3, 100).round(1)
    event_times = rng.exponential(preds)
    censoring_times = rng.exponential(4, 100)
    times = np.minimum(event_times, censoring_times).round(decimals)
    events = (event_times <= censoring_times).astype(int)

    assert calculate_concordance_naive(preds, times, events) == pytest.approx(
        concordance_index(times, preds, events)
    )
    dead = events == 1
    assert calculate_concordance_dead_only(preds, times, events) == pytest.approx(
        concordance_index(times[dead], preds[dead])
    )
