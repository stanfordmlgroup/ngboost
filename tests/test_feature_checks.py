"""fit records the features of X, and later calls reject X with other features."""

import warnings

import numpy as np
import pandas as pd
import pytest

from ngboost import NGBClassifier, NGBoost, NGBRegressor, NGBSurvival

PREDICT_METHODS = {
    NGBoost: ["predict", "pred_dist", "staged_predict", "staged_pred_dist"],
    NGBRegressor: ["predict", "pred_dist", "staged_predict", "staged_pred_dist"],
    NGBClassifier: [
        "predict",
        "pred_dist",
        "predict_proba",
        "staged_predict",
        "staged_pred_dist",
        "staged_predict_proba",
    ],
    NGBSurvival: ["predict", "pred_dist", "staged_predict", "staged_pred_dist"],
}

BAD_X = {
    "too many": (lambda X: np.hstack([X, X]), "X has 6 features, but .* 3 features"),
    "too few": (lambda X: X.iloc[:, :2], "feature names should match"),
    "other order": (lambda X: X[["c", "b", "a"]], "must be in the same order"),
    "other names": (lambda X: X.rename(columns={"c": "d"}), "unseen at fit time"),
}


def toy_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=list("abc"))
    y = X["a"] + rng.normal(size=60)
    return X, y


def fit_model(cls, X, y, **kwargs):
    model = cls(n_estimators=3, verbose=False, random_state=0)
    if cls is NGBClassifier:
        return model.fit(X, y > 0, **kwargs)
    if cls is NGBSurvival:
        return model.fit(X, np.exp(y), y > 0, **kwargs)
    return model.fit(X, y, **kwargs)


@pytest.mark.parametrize("case", BAD_X)
@pytest.mark.parametrize("cls", PREDICT_METHODS)
def test_predict_rejects_other_features(cls, case):
    X, y = toy_data()
    model = fit_model(cls, X, y)
    make_bad_X, message = BAD_X[case]

    assert model.n_features_in_ == 3
    assert list(model.feature_names_in_) == ["a", "b", "c"]
    for name in PREDICT_METHODS[cls]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # array after DataFrame
            with pytest.raises(ValueError, match=message):
                getattr(model, name)(make_bad_X(X))


def test_score_rejects_other_features():
    X, y = toy_data()
    model = fit_model(NGBRegressor, X, y)

    with pytest.raises(ValueError, match="must be in the same order"):
        model.score(X[["c", "b", "a"]], y)


@pytest.mark.parametrize("width", [2, 4])
def test_predict_rejects_other_width_without_names(width):
    X, y = toy_data()
    model = fit_model(NGBRegressor, X.to_numpy(), y)

    with pytest.raises(ValueError, match=f"X has {width} features"):
        model.predict(np.zeros((5, width)))


@pytest.mark.parametrize("cls", [NGBRegressor, NGBClassifier])
def test_partial_fit_rejects_other_features(cls):
    X, y = toy_data()
    model = fit_model(cls, X, y)
    target = y > 0 if cls is NGBClassifier else y

    with pytest.raises(ValueError, match="must be in the same order"):
        model.partial_fit(X[["c", "b", "a"]], target)
    assert len(model.base_models) == 3


@pytest.mark.parametrize("cls", [NGBRegressor, NGBSurvival])
def test_fit_rejects_validation_set_with_other_features(cls):
    X, y = toy_data()
    X_val = X[["c", "b", "a"]]
    if cls is NGBSurvival:
        val = {"X_val": X_val, "T_val": np.exp(y), "E_val": y > 0}
    else:
        val = {"X_val": X_val, "Y_val": y}

    with pytest.raises(ValueError, match="must be in the same order"):
        fit_model(cls, X, y, **val)


def test_refit_records_the_new_features():
    X, y = toy_data()
    model = fit_model(NGBRegressor, X, y)

    model.fit(X.to_numpy()[:, :2], y)

    assert model.n_features_in_ == 2
    assert not hasattr(model, "feature_names_in_")


def test_model_without_recorded_features_still_predicts():
    # a model saved by an older version of ngboost has neither attribute
    X, y = toy_data()
    model = fit_model(NGBRegressor, X, y)
    expected = model.predict(X)
    del model.n_features_in_, model.feature_names_in_

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(model.predict(X), expected)
