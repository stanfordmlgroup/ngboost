import numpy as np

from ngboost import NGBSurvival


def test_survival_fit_accepts_missing_values_in_X():
    # NGBRegressor and NGBClassifier accept NaN in X, and the default tree
    # learner handles it; NGBSurvival.fit must not reject it either
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 4))
    T = np.exp(0.5 * X[:, 0] + rng.normal(scale=0.3, size=120))
    E = rng.random(120) < 0.7
    X[rng.random(X.shape) < 0.1] = np.nan
    X_train, X_val = X[:90], X[90:]

    ngb = NGBSurvival(n_estimators=10, verbose=False, random_state=0)
    ngb.fit(X_train, T[:90], E[:90], X_val=X_val, T_val=T[90:], E_val=E[90:])

    assert len(ngb.evals_result["val"]["LOGSCORE"]) == 10
    assert np.all(np.isfinite(ngb.predict(X_val)))
