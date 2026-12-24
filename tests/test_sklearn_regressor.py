"""scikit-learn has to see NGBRegressor as a regressor."""

import numpy as np
import pytest
from sklearn.base import is_regressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge

from ngboost import NGBClassifier, NGBRegressor


def test_sklearn_sees_a_regressor():
    # issue #482
    assert is_regressor(NGBRegressor())
    assert not is_regressor(NGBClassifier())


@pytest.mark.parametrize("Ensemble", [VotingRegressor, StackingRegressor])
def test_regressor_in_sklearn_ensemble(Ensemble):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(80, 3))
    Y = X[:, 0] + rng.normal(scale=0.1, size=80)
    ngb = NGBRegressor(n_estimators=20, learning_rate=0.1, verbose=False)

    ensemble = Ensemble([("ngb", ngb), ("ridge", Ridge())]).fit(X, Y)

    assert np.corrcoef(ensemble.predict(X), Y)[0, 1] > 0.9


def test_regressor_score_is_negative_mean_score():
    # RegressorMixin has a score method that returns R^2
    rng = np.random.default_rng(6)
    X = rng.normal(size=(80, 3))
    Y = X[:, 0] + rng.normal(scale=0.1, size=80)
    ngb = NGBRegressor(n_estimators=20, verbose=False).fit(X, Y)

    assert ngb.score(X, Y) == pytest.approx(np.mean(ngb.pred_dist(X).logpdf(Y)))
