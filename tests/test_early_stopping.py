import numpy as np
import pytest

from ngboost import NGBRegressor


def _validation_data():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 3))
    Y = X[:, 0] - X[:, 1] + rng.normal(size=40)
    return X[:30], Y[:30], X[30:], Y[30:]


def test_constructor_early_stopping_uses_explicit_validation_weights():
    X, Y, X_val, Y_val = _validation_data()
    weights = np.linspace(0.5, 2, len(Y_val))
    model = NGBRegressor(
        n_estimators=6, early_stopping_rounds=2, verbose=False, random_state=0
    )
    model.fit(
        X,
        Y,
        X_val=X_val,
        Y_val=Y_val,
        sample_weight=np.ones(len(Y)),
        val_sample_weight=weights,
    )

    losses = model.evals_result["val"]["LOGSCORE"]
    assert len(losses) == len(model.base_models) > 0
    for itr, loss in enumerate(losses, start=1):
        dist = model.pred_dist(X_val, max_iter=itr)
        np.testing.assert_allclose(
            loss, np.average(-dist.logpdf(Y_val), weights=weights)
        )


def test_constructor_early_stopping_obeys_patience_on_explicit_validation():
    X, Y, X_val, Y_val = _validation_data()
    model = NGBRegressor(
        n_estimators=10, early_stopping_rounds=2, verbose=False, random_state=0
    )
    # The minimum is followed by exactly two rounds without improvement.
    losses = iter([3.0, 1.0, 2.0, 4.0])
    model.fit(X, Y, X_val=X_val, Y_val=Y_val, val_loss_monitor=lambda *_: next(losses))

    assert model.best_val_loss_itr == 1
    assert model.evals_result["val"]["LOGSCORE"] == [3.0, 1.0, 2.0, 4.0]
    assert len(model.base_models) == 4


@pytest.mark.parametrize("argument", ["sample_weight", "val_sample_weight"])
def test_constructor_early_stopping_rejects_one_sided_weights(argument):
    X, Y, X_val, Y_val = _validation_data()
    model = NGBRegressor(early_stopping_rounds=2, verbose=False)
    with pytest.raises(ValueError, match="sample weights"):
        model.fit(
            X,
            Y,
            X_val=X_val,
            Y_val=Y_val,
            **{
                argument: np.ones(len(Y) if argument == "sample_weight" else len(Y_val))
            },
        )


@pytest.mark.parametrize("missing", ["X_val", "Y_val"])
def test_constructor_early_stopping_rejects_incomplete_validation(missing):
    X, Y, X_val, Y_val = _validation_data()
    validation = {"X_val": X_val, "Y_val": Y_val}
    del validation[missing]
    model = NGBRegressor(early_stopping_rounds=2, verbose=False)
    with pytest.raises(ValueError, match="X_val or Y_val"):
        model.fit(X, Y, **validation)
