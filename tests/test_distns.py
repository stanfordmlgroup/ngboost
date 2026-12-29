import warnings
from typing import Tuple

import numpy as np
import pytest
import scipy.stats
import sympy as sp
from scipy.stats import multivariate_normal, norm
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from ngboost import NGBClassifier, NGBRegressor, NGBSurvival, distns
from ngboost.distns import (
    Bernoulli,
    Beta,
    Cauchy,
    ClassificationDistn,
    Distn,
    Exponential,
    Gamma,
    HalfNormal,
    LogNormal,
    MultivariateNormal,
    NegativeBinomial,
    Normal,
    NormalFixedMean,
    NormalFixedVar,
    RegressionDistn,
    T,
    TFixedDf,
    TFixedDfFixedVar,
    Weibull,
    k_categorical,
)
from ngboost.distns.cauchy import CauchyFixedVar
from ngboost.distns.sympy_utils import make_distribution
from ngboost.manifold import manifold
from ngboost.scores import CRPScore, LogScore, Score

# test all the dist methods and score implementation methods,#
# i.e. they all return proper shapes and sizes and types
# check metric lines up with defaults for lognormal where applicable


Tuple4Array = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
Tuple5Array = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# pylint: disable=redefined-outer-name
@pytest.fixture(scope="module")
def regression_data():
    data = fetch_california_housing()
    X, y = data["data"][:1000], data["target"][:1000]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test


@pytest.fixture(scope="module")
def classification_data():
    data = load_breast_cancer()
    X, y = data["data"][:1000], data["target"][:1000]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test


@pytest.mark.slow
@pytest.mark.parametrize(
    "dist",
    [
        Normal,
        NormalFixedVar,
        NormalFixedMean,
        HalfNormal,
        LogNormal,
        Exponential,
        Gamma,
        T,
        TFixedDf,
        TFixedDfFixedVar,
        Cauchy,
        Weibull,
    ],
)
@pytest.mark.parametrize(
    "learner",
    [
        DecisionTreeRegressor(criterion="squared_error", max_depth=3),
        DecisionTreeRegressor(criterion="squared_error", max_depth=5),
    ],
)
def test_dists_runs_on_examples_logscore(dist: Distn, learner, regression_data):
    X_train, X_test, y_train, y_test = regression_data
    # TODO: test early stopping features
    ngb = NGBRegressor(Dist=dist, Score=LogScore, Base=learner, verbose=False)
    ngb.fit(X_train, y_train)
    y_pred = ngb.predict(X_test)
    y_dist = ngb.pred_dist(X_test)
    # TODO: test properties of output


# Before df was capped, df ran away to infinity on these data within 60
# iterations, exp(log df) overflowed and the fit failed with NaN gradients
@pytest.mark.parametrize("units", [1.0, 1e4])
def test_t_df_stays_finite(units):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(500, 3))
    y = np.sin(np.pi * X[:, 0]) + X[:, 1] + 0.5 * rng.standard_t(5, size=500)
    ngb = NGBRegressor(Dist=T, n_estimators=100, verbose=False, random_state=0)
    ngb.fit(X, units * y)
    df = ngb.pred_dist(X).df
    assert np.all(np.isfinite(df))
    assert np.all(df <= T.max_df)


def test_t_df_is_capped():
    # a log df far above the cap, as boosting steps can give
    D = manifold(LogScore, T)(np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 800.0]]))
    np.testing.assert_allclose(D.df, [np.e, T.max_df])
    y = np.array([0.5, -2.0])
    assert np.all(np.isfinite(D.score(y)))
    assert np.all(np.isfinite(D.grad(y, natural=True)))


def test_t_no_push_above_cap():
    # Both rows are at the cap. Y near loc favors a larger df, an outlier a
    # smaller one. Boosting subtracts the gradient.
    D = manifold(LogScore, T)(np.array([[0.0, 0.0], [0.0, 0.0], [800.0, 800.0]]))
    grad = D.grad(np.array([0.1, 10.0]), natural=True)
    assert grad[0, 2] == 0
    assert grad[1, 2] > 0


@pytest.mark.slow
@pytest.mark.parametrize("dist", [Normal, LogNormal, Exponential])
@pytest.mark.parametrize(
    "learner",
    [
        DecisionTreeRegressor(criterion="squared_error", max_depth=3),
        DecisionTreeRegressor(criterion="squared_error", max_depth=5),
    ],
)
def test_dists_runs_on_examples_crpscore(dist: Distn, learner, regression_data):
    X_train, X_test, y_train, y_test = regression_data
    # TODO: test early stopping features
    ngb = NGBRegressor(Dist=dist, Score=CRPScore, Base=learner, verbose=False)
    ngb.fit(X_train, y_train)
    y_pred = ngb.predict(X_test)
    y_dist = ngb.pred_dist(X_test)
    # TODO: test properties of output


@pytest.mark.parametrize("dist", [LogNormal, Exponential])
@pytest.mark.parametrize("score", [LogScore, CRPScore])
@pytest.mark.parametrize(
    "learner",
    [
        DecisionTreeRegressor(criterion="squared_error", max_depth=3),
        DecisionTreeRegressor(criterion="squared_error", max_depth=5),
    ],
)
def test_survival_runs_on_examples(
    dist: Distn, score: Score, learner, california_housing_survival_data
):
    (
        X_train,
        X_test,
        T_surv_train,
        E_surv_train,
        Y_surv_test,
    ) = california_housing_survival_data
    # test early stopping features
    ngb = NGBSurvival(Dist=dist, Score=score, Base=learner, verbose=False)
    ngb.fit(X_train, T_surv_train, E_surv_train)
    y_pred = ngb.predict(X_test)
    y_dist = ngb.pred_dist(X_test)
    # test properties of output


@pytest.mark.slow
@pytest.mark.parametrize(
    "learner",
    [
        DecisionTreeRegressor(criterion="squared_error", max_depth=5),
        DecisionTreeRegressor(criterion="squared_error", max_depth=3),
    ],
)
def test_bernoulli(learner, classification_data: Tuple4Array):
    X_cls_train, X_cls_test, Y_cls_train, Y_cls_test = classification_data
    # test early stopping features
    # test other args, n_trees, LR, minibatching- args as fixture
    ngb = NGBClassifier(Dist=Bernoulli, Score=LogScore, Base=learner, verbose=False)
    ngb.fit(X_cls_train, Y_cls_train)
    y_pred = ngb.predict(X_cls_test)
    y_prob = ngb.predict_proba(X_cls_test)
    y_dist = ngb.pred_dist(X_cls_test)
    # test properties of output


@pytest.mark.slow
@pytest.mark.parametrize("k", [2, 4, 7])
@pytest.mark.parametrize(
    "learner",
    [
        DecisionTreeRegressor(criterion="squared_error", max_depth=5),
        DecisionTreeRegressor(criterion="squared_error", max_depth=3),
    ],
)
def test_categorical(k: int, learner, classification_data: Tuple4Array):
    X_train, X_test, y_train, _ = classification_data
    dist = k_categorical(k)
    y_train = np.random.randint(0, k, (len(y_train)))
    # test early stopping features
    ngb = NGBClassifier(Dist=dist, Score=LogScore, Base=learner, verbose=False)
    ngb.fit(X_train, y_train)
    y_pred = ngb.predict(X_test)
    y_prob = ngb.predict_proba(X_test)
    y_dist = ngb.pred_dist(X_test)
    # test properties of output


@pytest.mark.slow
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize(
    "learner",
    [
        DecisionTreeRegressor(criterion="squared_error", max_depth=5),
        DecisionTreeRegressor(criterion="squared_error", max_depth=3),
    ],
)
# Ignore the k=1 warning
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_multivariatenormal(k: int, learner):
    dist = MultivariateNormal(k)

    # Generate some sample data
    N = 500
    X_train = np.random.randn(N, k)
    y_fns = [np.sin, np.cos, np.exp]
    y_cols = [
        fn(X_train[:, num_col]).reshape(-1, 1) + np.random.randn(N, 1)
        for num_col, fn in enumerate(y_fns[:k])
    ]
    y_train = np.hstack(y_cols)
    X_test = np.random.randn(N, k)

    ngb = NGBRegressor(
        Dist=dist, Score=LogScore, Base=learner, verbose=False, n_estimators=50
    )
    ngb.fit(X_train, y_train)
    y_pred = ngb.predict(X_test)
    y_dist = ngb.pred_dist(X_test)

    mean = y_dist.mean
    sample = y_dist.rv()
    scipy_list = y_dist.scipy_distribution()


# Slicing and len. Distn.__getitem__ and Distn.__len__ read self._params, so
# every distribution has to store the params it was built from.

_N_ROWS = 6


def _concrete_distns():
    """The concrete distributions in ngboost.distns.__all__.

    k_categorical and MultivariateNormal are factories, so they are called
    with a small size. Distn, RegressionDistn and ClassificationDistn are
    abstract bases and are left out.
    """
    bases = (Distn, RegressionDistn, ClassificationDistn)
    factories = {
        "k_categorical": lambda: k_categorical(3),
        "MultivariateNormal": lambda: MultivariateNormal(2),
    }
    cases = []
    for name in distns.__all__:
        obj = getattr(distns, name)
        if name in factories:
            obj = factories[name]()
        if obj in bases:
            continue
        cases.append(pytest.param(obj, id=name))
    return cases


def _build(Dist):
    rng = np.random.default_rng(0)
    return Dist(rng.normal(scale=0.3, size=(Dist.n_params, _N_ROWS)))


def _rows(value, key):
    # a few distributions keep a scalar in params, such as the n of BetaBinomial
    return value if np.ndim(value) == 0 else value[key]


def test_concrete_distns_cover_all_exports():
    names = [case.id for case in _concrete_distns()]
    assert len(names) == len(set(names))
    assert {"Normal", "NormalFixedVar", "NormalFixedMean", "Bernoulli"} <= set(names)


@pytest.mark.parametrize("Dist", _concrete_distns())
def test_len(Dist):
    assert len(_build(Dist)) == _N_ROWS


@pytest.mark.parametrize("Dist", _concrete_distns())
def test_slice_keeps_class_and_params(Dist):
    dist = _build(Dist)
    sliced = dist[1:4]
    assert sliced.__class__ is Dist
    assert len(sliced) == 3
    assert sliced.params.keys() == dist.params.keys()
    for name, value in dist.params.items():
        np.testing.assert_allclose(sliced.params[name], _rows(value, slice(1, 4)))


@pytest.mark.parametrize("Dist", _concrete_distns())
def test_integer_index_keeps_class_and_params(Dist):
    dist = _build(Dist)
    single = dist[2]
    assert single.__class__ is Dist
    for name, value in dist.params.items():
        np.testing.assert_allclose(single.params[name], _rows(value, 2))


@pytest.mark.parametrize("Dist", _concrete_distns())
def test_fit_is_repeatable_with_random_state(Dist):
    # Some distributions estimate their metric from random samples (issue #484)
    X = np.random.default_rng(0).normal(size=(200, 3))
    source = Dist(np.zeros((Dist.n_params, 200)))
    source.rng = np.random.default_rng(1)
    if hasattr(source, "sample"):
        Y = np.asarray(source.sample(1)[0])
    else:
        Y = source.rvs(random_state=source.rng)
    learner = NGBClassifier if issubclass(Dist, ClassificationDistn) else NGBRegressor

    def fit(random_state):
        # with minibatches, the seed changes the fit of every distribution
        model = learner(
            Dist=Dist,
            n_estimators=5,
            minibatch_frac=0.5,
            random_state=random_state,
            verbose=False,
        )
        return model.fit(X, Y).pred_param(X)

    np.testing.assert_array_equal(fit(0), fit(0))
    assert not np.array_equal(fit(0), fit(1))


class _LaplaceLogScore(LogScore):
    """No metric of its own, so it uses the Monte Carlo metric of LogScore."""

    # pylint: disable=no-member

    def score(self, Y):
        return -self.dist.logpdf(Y)

    def d_score(self, Y):
        D = np.zeros((len(Y), 2))
        D[:, 0] = np.sign(self.loc - Y) / self.scale
        D[:, 1] = 1 - np.abs(self.loc - Y) / self.scale
        return D


class _CustomLaplace(RegressionDistn):
    n_params = 2
    scores = [_LaplaceLogScore]

    def __init__(self, params):
        super().__init__(params)
        self.loc, self.scale = params[0], np.exp(params[1])
        self.dist = scipy.stats.laplace(loc=self.loc, scale=self.scale)

    def fit(Y):  # pylint: disable=no-self-argument
        loc, scale = scipy.stats.laplace.fit(Y)
        return np.array([loc, np.log(scale)])

    def sample(self, m):
        return np.array([self.dist.rvs(random_state=self.rng) for _ in range(m)])


class _CustomLaplaceGlobalSample(_CustomLaplace):
    def sample(self, m):  # does not know of self.rng
        return np.array([np.random.laplace(self.loc, self.scale) for _ in range(m)])


def test_custom_distribution_with_monte_carlo_metric():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    Y = X[:, 0] + rng.laplace(size=100)

    def fit(Dist):
        model = NGBRegressor(Dist=Dist, n_estimators=5, random_state=0, verbose=False)
        return model.fit(X, Y).pred_param(X)

    np.testing.assert_array_equal(fit(_CustomLaplace), fit(_CustomLaplace))
    assert np.all(np.isfinite(fit(_CustomLaplaceGlobalSample)))


@pytest.mark.parametrize(
    "Dist, expected_loc, expected_scale",
    [
        (NormalFixedVar, lambda p: p[0], lambda p: np.ones(len(p[0]))),
        (NormalFixedMean, lambda p: np.zeros(len(p[0])), lambda p: np.exp(p[0])),
    ],
    ids=["NormalFixedVar", "NormalFixedMean"],
)
def test_normal_fixed_slice_matches_rows(Dist, expected_loc, expected_scale):
    params = np.random.default_rng(1).normal(size=(1, 8))
    dist = Dist(params)
    rows = slice(2, 7)
    sliced = dist[rows]
    assert sliced.__class__ is Dist
    assert len(dist) == 8
    assert len(sliced) == 5
    np.testing.assert_allclose(sliced.loc, expected_loc(params)[rows])
    np.testing.assert_allclose(sliced.scale, expected_scale(params)[rows])
    np.testing.assert_allclose(sliced.params["loc"], sliced.loc)
    np.testing.assert_allclose(sliced.params["scale"], sliced.scale)
    y = np.linspace(-1, 1, 8)
    np.testing.assert_allclose(
        sliced.dist.logpdf(y[rows]), dist.dist.logpdf(y)[rows], rtol=1e-12
    )


@pytest.mark.parametrize("Dist", [NormalFixedVar, NormalFixedMean])
def test_normal_fixed_fitted_prediction_supports_len_and_slice(Dist):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 3))
    Y = X[:, 0] + rng.normal(size=60)
    ngb = NGBRegressor(Dist=Dist, n_estimators=5, verbose=False).fit(X, Y)
    pred = ngb.pred_dist(X)
    assert len(pred) == 60
    sliced = pred[0:2]
    assert sliced.__class__ is Dist
    assert len(sliced) == 2
    np.testing.assert_allclose(sliced.loc, pred.loc[0:2])
    np.testing.assert_allclose(sliced.scale, pred.scale[0:2])
    np.testing.assert_allclose(pred[0].loc, pred.loc[0])


# Distn.__getitem__ passes one-dimensional params to the constructor for an
# integer key, so dist[i] has no row axis, as with numpy. Categorical and
# MultivariateNormal used to need two-dimensional params.


@pytest.mark.parametrize(
    "Dist", [Bernoulli, k_categorical(3)], ids=["Bernoulli", "k_categorical"]
)
def test_categorical_integer_index_gives_one_row(Dist):
    dist = _build(Dist)
    for i in [2, -1]:
        single = dist[i]
        np.testing.assert_allclose(single.class_probs(), dist.class_probs()[i])
        assert single.predict() == dist.predict()[i]
        samples = single.sample(50)
        assert samples.shape == (50,)
        assert set(samples) <= set(range(Dist.K_))
    np.testing.assert_allclose([d.class_probs() for d in dist], dist.class_probs())


@pytest.mark.parametrize("k", [2, 3])
def test_multivariatenormal_integer_index_gives_one_row(k):
    dist = _build(MultivariateNormal(k))
    Y = np.random.default_rng(3).normal(size=(_N_ROWS, k))
    for i in [2, -1]:
        single = dist[i]
        np.testing.assert_allclose(single.predict(), dist.predict()[i])
        np.testing.assert_allclose(single.cov, dist.cov[i])
        np.testing.assert_allclose(single.logpdf(Y[i]), dist.logpdf(Y)[i])
        np.testing.assert_allclose(
            single.scipy_distribution().logpdf(Y[i]), dist.logpdf(Y)[i]
        )
        assert np.shape(single.sample(20)) == (20, k)
    # one distribution evaluated at several points
    np.testing.assert_allclose(single.logpdf(Y), [single.logpdf(y) for y in Y])


def test_integer_index_of_fitted_classifier_and_mvn():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0).astype(int)
    clf = NGBClassifier(Dist=k_categorical(3), n_estimators=5, verbose=False)
    clf.fit(X, y)
    pred = clf.pred_dist(X)
    np.testing.assert_allclose(pred[0].class_probs(), clf.predict_proba(X)[0])
    assert pred[0].predict() == clf.predict(X)[0]

    Y = np.column_stack([X[:, 0], X[:, 1]]) + rng.normal(size=(60, 2))
    reg = NGBRegressor(Dist=MultivariateNormal(2), n_estimators=5, verbose=False)
    reg.fit(X, Y)
    pred = reg.pred_dist(X)
    np.testing.assert_allclose(pred[0].predict(), reg.predict(X)[0])
    np.testing.assert_allclose(pred[0].logpdf(Y[0]), pred.logpdf(Y)[0])


def _mvn_with_cov(cov, N=4):
    """N MultivariateNormal rows with means 0, ..., p - 1 and covariance cov"""
    p = cov.shape[0]
    # the internal parameters are the means and the lower triangle of L, where
    # inv(cov) = L @ L.T and the diagonal of L is on the log scale
    L = np.linalg.cholesky(np.linalg.inv(cov))
    L[np.diag_indices(p)] = np.log(L[np.diag_indices(p)])
    theta = np.concatenate([np.arange(p, dtype=float), L[np.tril_indices(p)]])
    return MultivariateNormal(p)(np.tile(theta[:, None], (1, N)))


def test_multivariatenormal_params_cov():
    cov = np.array([[2.0, 0.6, 0.0], [0.6, 1.0, -0.3], [0.0, -0.3, 0.5]])
    dist = _mvn_with_cov(cov)
    params = dist.params

    assert list(params) == ["loc", "cov"]
    np.testing.assert_allclose(params["loc"], np.tile([0.0, 1.0, 2.0], (4, 1)))
    # get_chol_factor adds 1e-6 to the diagonal of L, so the match is not exact
    np.testing.assert_allclose(
        params["cov"], np.broadcast_to(cov, (4, 3, 3)), rtol=1e-4, atol=1e-5
    )
    np.testing.assert_array_equal(params["cov"], dist.cov)

    # the names fit scipy.stats.multivariate_normal row by row
    Y = np.random.default_rng(0).normal(size=(4, 3))
    scipy_logpdf = [
        multivariate_normal(mean=params["loc"][i], cov=params["cov"][i]).logpdf(Y[i])
        for i in range(4)
    ]
    np.testing.assert_allclose(scipy_logpdf, dist.logpdf(Y))


def test_multivariatenormal_params_scale_is_deprecated():
    dist = _mvn_with_cov(np.array([[1.0, 0.3], [0.3, 2.0]]))
    params = dist.params

    with pytest.warns(FutureWarning, match=r"Use params\['cov'\]") as record:
        scale = params["scale"]
    assert record[0].filename == __file__
    np.testing.assert_array_equal(scale, params["cov"])

    with pytest.warns(FutureWarning, match=r"Use params\['cov'\]") as record:
        scale = params.get("scale")
    assert record[0].filename == __file__
    np.testing.assert_array_equal(scale, params["cov"])

    # the other keys work as in a plain dict and give no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert dict(params.items()).keys() == {"loc", "cov"}
        np.testing.assert_array_equal(params["loc"], dist.loc)
        np.testing.assert_array_equal(params.get("cov"), dist.cov)
        assert params.get("df") is None
        with pytest.raises(KeyError):
            params["df"]  # pylint: disable=pointless-statement


@pytest.mark.parametrize(
    "dist_class, expected_df",
    [
        (T, None),
        (TFixedDf, 3.0),
        (TFixedDfFixedVar, 3.0),
    ],
)
def test_t_family_params_match_scipy(dist_class, expected_df):
    rng = np.random.default_rng(0)
    n = 20
    raw_params = rng.normal(size=(dist_class.n_params, n))
    dist = dist_class(raw_params)
    params = dist.params

    # df is reported next to loc and scale, and loc is the first raw parameter
    assert set(params) == {"loc", "scale", "df"}
    np.testing.assert_allclose(params["loc"], raw_params[0])
    np.testing.assert_allclose(params["df"], dist.df)
    if expected_df is not None:
        np.testing.assert_allclose(params["df"], expected_df)

    # the params are enough to rebuild the same distribution in scipy
    y = rng.normal(size=n)
    frozen = scipy.stats.t(**params)
    np.testing.assert_allclose(frozen.logpdf(y), dist.logpdf(y))
    np.testing.assert_allclose(frozen.ppf(0.9), dist.ppf(0.9))


@pytest.mark.parametrize("dist_class", [Cauchy, CauchyFixedVar])
def test_cauchy_params_match_scipy_cauchy(dist_class):
    rng = np.random.default_rng(0)
    n = 20
    raw_params = rng.normal(size=(dist_class.n_params, n))
    dist = dist_class(raw_params)
    params = dist.params

    # scipy.stats.cauchy has no df, so params has loc and scale only
    assert set(params) == {"loc", "scale"}
    np.testing.assert_allclose(params["loc"], raw_params[0])

    y = rng.normal(size=n)
    frozen = scipy.stats.cauchy(**params)
    np.testing.assert_allclose(frozen.logpdf(y), dist.logpdf(y))
    np.testing.assert_allclose(frozen.ppf(0.9), dist.ppf(0.9))


def test_negative_binomial_matches_scipy():
    mu, n = np.array([0.5, 4.0, 30.0]), np.array([0.3, 2.0, 50.0])
    dist = manifold(LogScore, NegativeBinomial)(np.log(np.vstack([mu, n])))
    ref = scipy.stats.nbinom(n, n / (n + mu))
    y = np.array([0, 3, 41])
    assert np.allclose(dist.score(y), -ref.logpmf(y))
    assert np.allclose(dist.mean(), mu)
    assert np.allclose(dist.var(), mu + mu**2 / n)
    assert np.array_equal(dist.ppf(0.9), ref.ppf(0.9))


def test_negative_binomial_fit():
    Y = scipy.stats.nbinom(2.0, 0.5).rvs(size=20000, random_state=0)  # mu is 2
    log_mu, log_n = NegativeBinomial.fit(Y)
    assert np.exp(log_mu) == pytest.approx(2.0, rel=0.05)
    assert np.exp(log_n) == pytest.approx(2.0, rel=0.2)
    with pytest.raises(ValueError, match="counts"):
        NegativeBinomial.fit(np.array([0.0, 1.5, 3.0]))


@pytest.mark.slow
def test_negative_binomial_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3))
    mu = np.exp(1 + X[:, 0])
    Y = scipy.stats.nbinom(2.0, 2.0 / (2.0 + mu)).rvs(random_state=rng)
    ngb = NGBRegressor(
        Dist=NegativeBinomial, n_estimators=200, random_state=0, verbose=False
    )
    ngb.fit(X, Y)
    assert np.corrcoef(ngb.predict(X), mu)[0, 1] > 0.9
    assert np.median(ngb.pred_dist(X).params["n"]) == pytest.approx(2.0, rel=0.3)


@pytest.mark.parametrize("dist", [Beta, NegativeBinomial])
def test_factory_sample_shape(dist):
    assert dist(np.zeros((dist.n_params, 3))).sample(4).shape == (4, 3)


def test_factory_scipy_expression_needs_fit_fn():
    mu, n, y = sp.symbols("mu n y", positive=True)
    with pytest.raises(ValueError, match="fit_fn"):
        make_distribution(
            params=[(mu, True), (n, True)],
            y=y,
            score_expr=(y - mu) ** 2 / n,
            scipy_dist_cls=scipy.stats.nbinom,
            scipy_kwarg_map={"n": n, "p": n / (n + mu)},
        )


@pytest.mark.parametrize("factor", [0.1, 1.0, 10.0])
@pytest.mark.parametrize(
    "values",
    [
        [-2.0, -1.0, 1.0, 2.0],
        [1.0, 2.0, 3.0, 4.0],
        [3.0, 3.0, 3.0, 3.0],
    ],
    ids=["centered", "shifted", "constant_nonzero"],
)
def test_normal_fixed_mean_marginal_fit(values, factor):
    y = factor * np.array(values)
    params = np.asarray(NormalFixedMean.fit(y)).reshape(1, 1)
    fitted = manifold(LogScore, NormalFixedMean)(params)
    # With the mean fixed at zero, the MLE variance is the second moment.
    expected_scale = np.sqrt(np.mean(y**2))
    np.testing.assert_allclose(fitted.scale, expected_scale)
    np.testing.assert_allclose(params[0], np.log(expected_scale))
    np.testing.assert_allclose(
        fitted.logpdf(y), norm.logpdf(y, loc=0, scale=expected_scale)
    )
    np.testing.assert_allclose(fitted.d_score(y).mean(axis=0), 0, atol=1e-14)
    for scale in [expected_scale / 2, expected_scale * 2]:
        assert fitted.total_score(y) < -norm.logpdf(y, loc=0, scale=scale).mean()


@pytest.mark.parametrize("score", [LogScore, CRPScore])
def test_normal_fixed_mean_regressor_refit(score):
    X = np.arange(4).reshape(-1, 1)
    model = NGBRegressor(
        Dist=NormalFixedMean, Score=score, n_estimators=0, verbose=False
    )
    for y in [np.array([-2.0, -1.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0, 4.0])]:
        model.fit(X, y)
        prediction = model.pred_dist(X)
        expected_scale = np.sqrt(np.mean(y**2))
        np.testing.assert_allclose(prediction.loc, 0)
        np.testing.assert_allclose(prediction.scale, expected_scale)
        np.testing.assert_allclose(
            prediction.logpdf(y), norm.logpdf(y, loc=0, scale=expected_scale)
        )


@pytest.mark.parametrize("score", [LogScore, CRPScore])
def test_normal_fixed_mean_first_boosting_round(score):
    X = np.arange(4).reshape(-1, 1)
    y = np.array([1.0, 2.0, 3.0, 4.0])
    starting_scales = []

    def monitor(distribution, targets, weights):
        starting_scales.append(distribution.scale.copy())
        return distribution.total_score(targets, sample_weight=weights)

    model = NGBRegressor(
        Dist=NormalFixedMean,
        Score=score,
        n_estimators=1,
        verbose=False,
        random_state=0,
    ).fit(X, y, train_loss_monitor=monitor)
    assert len(starting_scales) == 1
    np.testing.assert_allclose(starting_scales[0], np.sqrt(np.mean(y**2)))
    assert len(model.base_models) == 1
    assert np.all(np.isfinite(model.pred_dist(X).scale))


def test_normal_fixed_mean_weighted_fit_matches_repeated_rows():
    # integer weights, zeros included, must give the fit to the repeated rows
    rng = np.random.default_rng(5)
    y = rng.normal(loc=1.0, size=200)
    counts = rng.integers(0, 4, size=200)
    np.testing.assert_allclose(
        NormalFixedMean.fit(y, sample_weight=counts.astype(float)),
        NormalFixedMean.fit(np.repeat(y, counts)),
    )
