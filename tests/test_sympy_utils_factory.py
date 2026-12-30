"""Tests for the SymPy distribution factory branches in sympy_utils."""

import numpy as np
import pytest
import scipy.stats
import sympy as sp
import sympy.stats as symstats

from ngboost.distns.sympy_utils import (
    _caller_module_name,
    make_distribution,
    make_sympy_log_score,
)

a, b, y = sp.symbols("a b y")
alpha, beta, y_positive = sp.symbols("alpha beta y_positive", positive=True)
n = sp.symbols("n", positive=True)


def test_make_sympy_log_score_requires_score_or_dist():
    with pytest.raises(ValueError, match="At least one of score_expr or sympy_dist"):
        make_sympy_log_score(params=[(a, False)], y=y)


def test_make_sympy_log_score_rejects_non_bernoulli_piecewise():
    die = symstats.Die("D", 6)
    with pytest.raises(ValueError, match="Piecewise density"):
        make_sympy_log_score(params=[(a, True)], y=y, sympy_dist=die)


def test_make_distribution_rejects_scipy_dist_with_class_probs():
    with pytest.raises(ValueError, match="mutually exclusive"):
        make_distribution(
            params=[(a, False)],
            y=y,
            score_expr=sp.Integer(1),
            class_prob_exprs=[a, 1 - a],
            scipy_dist_cls=scipy.stats.beta,
        )


def test_make_distribution_requires_two_class_probs():
    with pytest.raises(ValueError, match="at least 2 expressions"):
        make_distribution(
            params=[(a, False)],
            y=y,
            score_expr=sp.Integer(1),
            class_prob_exprs=[a],
        )


def test_make_distribution_uses_custom_callbacks():
    calls = []

    def fit_fn(Y):
        calls.append(("fit", tuple(np.asarray(Y, dtype=float))))
        return np.array([0.5, 1.5])

    def sample_fn(self, m):
        calls.append(("sample", m))
        return np.full((m, len(self._params[0])), 2.5)

    def mean_fn(self):
        calls.append(("mean",))
        return np.full(len(self._params[0]), 3.5)

    Custom = make_distribution(
        params=[(a, False), (b, False)],
        y=y,
        score_expr=sp.Integer(1),
        fit_fn=fit_fn,
        sample_fn=sample_fn,
        mean_fn=mean_fn,
        name="Custom",
    )
    dist = Custom(np.array([[0.0, 1.0], [0.0, 0.0]]))

    np.testing.assert_allclose(dist.mean(), [3.5, 3.5])
    np.testing.assert_allclose(dist.sample(3), np.full((3, 2), 2.5))
    np.testing.assert_allclose(Custom.fit([1.0, 2.0]), [0.5, 1.5])
    assert calls == [
        ("mean",),
        ("sample", 3),
        ("fit", (1.0, 2.0)),
    ]


def test_make_distribution_without_sampler_raises():
    NoSample = make_distribution(
        params=[(a, False), (b, False)],
        y=y,
        score_expr=sp.Integer(1),
        name="NoSample",
    )
    dist = NoSample(np.array([[0.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(NotImplementedError, match="NoSample.sample"):
        dist.sample(2)


def test_make_distribution_mean_falls_back_to_sample_average():
    MCFallback = make_distribution(
        params=[(a, False), (b, False)],
        y=y,
        score_expr=sp.Integer(1),
        sample_fn=lambda self, m: np.full((m, len(self._params[0])), 3.0),
        name="MCFallback",
    )
    dist = MCFallback(np.array([[0.0, 1.0], [0.0, 0.0]]))
    np.testing.assert_allclose(dist.mean(), [3.0, 3.0])


def test_make_distribution_scipy_delegation_and_auto_fit():
    BetaD = make_distribution(
        params=[(alpha, True), (beta, True)],
        y=y_positive,
        sympy_dist=symstats.Beta("Y", alpha, beta),
        scipy_dist_cls=scipy.stats.beta,
        scipy_kwarg_map={"a": alpha, "b": beta},
        name="BetaD",
    )
    dist = BetaD(np.array([[0.0, 1.0], [0.0, 0.0]]))

    assert dist.dist.dist.name == "beta"
    np.testing.assert_allclose(dist.mean(), [0.5, np.e / (np.e + 1.0)])
    np.testing.assert_allclose(dist[0].mean(), 0.5)
    assert dist[0].dist.dist.name == "beta"
    assert dist.sample(2).shape == (2, 2)
    with pytest.raises(AttributeError):
        dist.no_such_attribute

    fitted = BetaD.fit(np.array([0.2, 0.3, 0.4, 0.5]))
    assert fitted.shape == (2,)
    assert np.all(np.isfinite(fitted))


def test_make_distribution_scipy_fit_requires_mapped_parameter():
    BadMap = make_distribution(
        params=[(alpha, True), (beta, True)],
        y=y_positive,
        sympy_dist=symstats.Beta("Y", alpha, beta),
        scipy_dist_cls=scipy.stats.beta,
        scipy_kwarg_map={"a": alpha},
        name="BadMap",
    )
    with pytest.raises(ValueError, match="not found in scipy_kwarg_map"):
        BadMap.fit(np.array([0.2, 0.3]))


def test_make_distribution_extra_params_defaults_and_slicing():
    BetaWithN = make_distribution(
        params=[(alpha, True), (beta, True)],
        y=y_positive,
        sympy_dist=symstats.Beta("Y", alpha, beta),
        scipy_dist_cls=scipy.stats.beta,
        scipy_kwarg_map={"a": alpha, "b": beta},
        extra_params=[(n, 7)],
        name="BetaWithN",
    )
    dist = BetaWithN(np.array([[0.0, 1.0], [0.0, 0.0]]), n=5)
    assert dist.params["n"] == 5
    assert dist[0].params["n"] == 5
    assert dist[0].dist.kwds == {"a": 1.0, "b": 1.0}

    defaulted = BetaWithN(np.array([[0.0], [0.0]]))
    assert defaulted.n == 7


def test_classification_class_probs_and_sampling():
    Classifier = make_distribution(
        params=[(a, False), (b, False)],
        y=y,
        score_expr=sp.Integer(1),
        class_prob_exprs=[a, b],
        name="Classifier",
    )
    single = Classifier(np.array([[1.0], [1.0]]))
    np.testing.assert_allclose(single.class_probs(), [[0.5, 0.5]])
    assert single.sample(4).shape == (4,)

    multi = Classifier(np.array([[1.0, 3.0], [1.0, 1.0]]))
    np.testing.assert_allclose(multi.class_probs(), [[0.5, 0.5], [0.75, 0.25]])
    assert multi.sample(4).shape == (4, 2)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ([[-1.0], [2.0]], "negative values"),
        ([[0.0], [0.0]], "row sum must be positive"),
        ([[np.nan], [1.0]], "non-finite values"),
    ],
)
def test_classification_class_probs_rejects_invalid_values(params, message):
    Classifier = make_distribution(
        params=[(a, False), (b, False)],
        y=y,
        score_expr=sp.Integer(1),
        class_prob_exprs=[a, b],
        name="Classifier",
    )
    dist = Classifier(np.array(params))
    with pytest.raises(ValueError, match=message):
        dist.class_probs()


def test_caller_module_name_returns_none_for_invalid_depth():
    assert _caller_module_name(100000) is None
