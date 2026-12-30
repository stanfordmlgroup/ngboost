import numpy as np
import pytest

from ngboost import NGBRegressor


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = X[:, 0] + rng.normal(scale=0.1, size=60)
    return X, y


def test_early_stopping_with_passed_validation_data():
    X, y = _data()
    X_val, y_val = X[:10], y[:10]
    X_train, y_train = X[10:], y[10:]
    model = NGBRegressor(
        n_estimators=5,
        early_stopping_rounds=2,
        verbose=False,
        random_state=0,
    ).fit(X_train, y_train, X_val=X_val, Y_val=y_val)
    assert model.best_val_loss_itr is not None
    assert "val" in model.evals_result


def test_early_stopping_requires_both_validation_parts():
    X, y = _data()
    model = NGBRegressor(
        n_estimators=5, early_stopping_rounds=2, verbose=False
    )
    with pytest.raises(ValueError, match="Inconsistent Validation data"):
        model.fit(X, y, X_val=X[:10])
    with pytest.raises(ValueError, match="Inconsistent Validation data"):
        model.fit(X, y, Y_val=y[:10])


def test_early_stopping_validation_weights_must_match():
    X, y = _data()
    weights = np.ones(len(X))
    model = NGBRegressor(
        n_estimators=5, early_stopping_rounds=2, verbose=False
    )
    with pytest.raises(ValueError, match="missing sample weights"):
        model.fit(
            X, y, X_val=X[:10], Y_val=y[:10], sample_weight=weights
        )
    with pytest.raises(ValueError, match="sample weights mismatch"):
        model.fit(
            X,
            y,
            X_val=X[:10],
            Y_val=y[:10],
            val_sample_weight=weights[:10],
        )


def test_early_stopping_with_both_validation_weights():
    X, y = _data()
    weights = np.linspace(0.5, 1.5, len(X))
    model = NGBRegressor(
        n_estimators=5,
        early_stopping_rounds=2,
        verbose=False,
        random_state=0,
    ).fit(
        X[10:],
        y[10:],
        X_val=X[:10],
        Y_val=y[:10],
        sample_weight=weights[10:],
        val_sample_weight=weights[:10],
    )
    assert model.best_val_loss_itr is not None

