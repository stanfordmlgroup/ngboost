"""Estimator scores pair each prediction with the target in the same row."""

import numpy as np
import pandas as pd
import pytest

from ngboost import NGBRegressor
from ngboost.distns import MultivariateNormal
from ngboost.scores import CRPScore, LogScore


@pytest.mark.parametrize("score", [LogScore, CRPScore])
def test_score_pairs_column_targets_by_row(score):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    Y = X[:, 0] + rng.normal(size=len(X))
    ngb = NGBRegressor(Score=score, n_estimators=5, verbose=False, random_state=0)
    ngb.fit(X, Y)

    expected = ngb.score(X, Y)
    assert ngb.score(X, Y[:, None]) == pytest.approx(expected)
    assert ngb.score(X, pd.DataFrame({"target": Y})) == pytest.approx(expected)


def test_score_requires_one_target_per_row():
    X = np.arange(8).reshape(-1, 1)
    Y = X[:, 0] ** 2
    ngb = NGBRegressor(n_estimators=2, verbose=False, random_state=0).fit(X, Y)
    with pytest.raises(ValueError, match="inconsistent"):
        ngb.score(X, Y[:1])


def test_score_keeps_multivariate_targets():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    Y = rng.normal(size=(20, 2))
    ngb = NGBRegressor(
        Dist=MultivariateNormal(2), n_estimators=2, verbose=False, random_state=0
    ).fit(X, Y)
    assert ngb.score(X, Y) == pytest.approx(ngb.pred_dist(X).logpdf(Y).mean())
