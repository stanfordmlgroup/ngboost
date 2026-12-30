"""Tests that NGBRegressor integrates with scikit-learn meta-estimators."""

import numpy as np
from sklearn.base import is_regressor
from sklearn.datasets import load_diabetes
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from ngboost import NGBRegressor


def _data():
    X, y = load_diabetes(return_X_y=True)
    return X[:120], y[:120]


def test_is_regressor():
    assert is_regressor(NGBRegressor(verbose=False))


def test_voting_regressor_accepts_ngboost():
    X, y = _data()
    model = VotingRegressor(
        [
            ("ngb", NGBRegressor(n_estimators=5, verbose=False)),
            ("ridge", Ridge()),
        ]
    )
    model.fit(X, y)
    assert model.predict(X[:3]).shape == (3,)


def test_stacking_regressor_accepts_ngboost():
    X, y = _data()
    model = StackingRegressor(
        [
            ("ngb", NGBRegressor(n_estimators=5, verbose=False)),
            ("tree", DecisionTreeRegressor(max_depth=2, random_state=0)),
        ],
        final_estimator=Ridge(),
    )
    model.fit(X, y)
    assert model.predict(X[:3]).shape == (3,)


def test_score_keeps_negative_mean_scoring_rule():
    X, y = _data()
    model = NGBRegressor(n_estimators=5, verbose=False).fit(X, y)
    expected = -model.Manifold(model.pred_dist(X)._params).total_score(y)
    assert np.isclose(model.score(X, y), expected)
