import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from ngboost import NGBClassifier, NGBRegressor


def test_early_stopping_is_quiet_when_verbose_false(capsys):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = X[:, 0] + rng.normal(scale=0.1, size=40)
    NGBRegressor(
        n_estimators=3, early_stopping_rounds=2, verbose=False, random_state=0
    ).fit(X, y)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_predict_before_fit_raises_not_fitted_error():
    X = np.zeros((3, 2))
    for model in (NGBRegressor(verbose=False), NGBClassifier(verbose=False)):
        with pytest.raises(NotFittedError):
            model.predict(X)
        with pytest.raises(NotFittedError):
            model.pred_dist(X)
        with pytest.raises(NotFittedError):
            model.staged_pred_dist(X)


def test_zero_estimators_is_fitted_and_predicts():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 2))
    y = X[:, 0] + rng.normal(scale=0.1, size=30)
    model = NGBRegressor(n_estimators=0, verbose=False).fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (len(X),)
    assert np.allclose(preds, model.init_params[0], rtol=0.2, atol=1.0)
