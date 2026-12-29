# pylint: disable=unnecessary-lambda-assignment
from typing import List, Tuple

import numpy as np
import pytest
import scipy.special
from scipy.integrate import quad
from scipy.optimize import approx_fprime
from scipy.stats import expon, lognorm

from ngboost.distns import (
    Beta,
    BetaBernoulli,
    BetaBinomial,
    BetaBinomialEstN,
    Cauchy,
    Distn,
    Exponential,
    Gamma,
    HalfNormal,
    Laplace,
    LogitNormal,
    LogNormal,
    MultivariateNormal,
    NegativeBinomial,
    Normal,
    NormalFixedMean,
    NormalFixedVar,
    Poisson,
    T,
    TFixedDf,
    TFixedDfFixedVar,
    Weibull,
)
from ngboost.distns.utils import SurvivalDistnClass
from ngboost.helpers import Y_from_censored
from ngboost.manifold import manifold
from ngboost.scores import CRPScore, LogScore, Score

DistScore = Tuple[Distn, Score]


def sample_metric(manifold_obj, n_mc_samples=1000):
    """
    Copied from LogScore.
    This can be removed if LogScore.metric is accessible
    after inheritance

    Args:
        n_mc_samples: Number of samples to estimate metric with
        manifold_obj (Manifold): A manifold with d_score and sample attributes

    Returns:
        An estimate of the fisher information

    """
    grads = np.stack(
        [manifold_obj.d_score(np.array([Y])) for Y in manifold_obj.sample(n_mc_samples)]
    )
    return np.mean(np.einsum("sik,sij->sijk", grads, grads), axis=0)


def test_monte_carlo_metric_matches_batch_average(monkeypatch):
    # Compare the same count draws and check the sampler is called just once.
    params = np.log([[2, 3, 5], [4, 2, 1], [5, 7, 9]])
    dist = manifold(LogScore, BetaBinomialEstN)(params)
    draws = np.array([[0, 1, 7], [2, 3, 9], [5, 2, 8], [1, 4, 6]])
    calls = []

    def sample(n):
        calls.append(n)
        return draws[:n]

    monkeypatch.setattr(dist, "sample", sample)
    actual = LogScore.metric(dist, len(draws))
    assert calls == [len(draws)]
    grads = np.stack([dist.d_score(y) for y in draws])
    expected = np.einsum("sij,sik->ijk", grads, grads) / len(draws)
    np.testing.assert_allclose(actual, expected)


class _GradientDraws(LogScore):
    """Supply known gradients without sampling a particular distribution."""

    def __init__(self, gradients):
        self.gradients = gradients

    def sample(self, n):
        return iter(self.gradients[:n])

    @staticmethod
    def d_score(y):
        return y


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32])
def test_monte_carlo_metric_precision(dtype):
    # Squaring 100 fits in float16 but summing ten squares overflows it.
    draws = np.array([[[100, -2]], [[1, 3]]] * 10, dtype=dtype)
    actual = _GradientDraws(draws).metric(len(draws))
    expected = np.mean(np.einsum("sij,sik->sijk", draws, draws), axis=0)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected)


def test_monte_carlo_metric_promotes_mixed_precision():
    draws = [np.ones((1, 1), dtype=np.float32), np.array([[1 + 1e-9]])]
    result = _GradientDraws(draws).metric(2)
    assert result.dtype == np.float64
    assert result.item() == pytest.approx(1 + 1e-9, abs=1e-14)


def test_monte_carlo_metric_rejects_empty_or_inconsistent_draws():
    # Broadcasting a one-row gradient over the other rows would silently
    # mix the estimates for different observations.
    draws = [np.ones((2, 2)), np.ones((1, 2))]
    with pytest.raises(ValueError):
        _GradientDraws(draws).metric(0)
    with pytest.raises(ValueError):
        _GradientDraws(draws).metric(2)


def estimate_grad_err(params: np.ndarray, manifold_test):
    """
    Args:
        params: Initial parameters to test around
        manifold_test (Manifold): The manifold to obtain errors for

    Returns:
        grad_err: An gradient error estimate using finite differences
                    and manifold_test.d_score()

    """
    D = manifold_test(params)
    # The y data to evaluate the score/gradient at
    y = D.sample(1)

    # The following returns the gradient for parameters x
    grad = lambda x: manifold_test(x.reshape(-1, 1)).score(y)
    grad_approx = approx_fprime(params.flatten(), grad, 1e-6)
    grad_true = D.d_score(y)
    err = np.linalg.norm(grad_approx - grad_true)
    grad_err = err / D.n_params
    return grad_err


def estimate_metric_err(params: np.ndarray, manifold_test):
    """
    Args:
        params: Initial parameters to test around
        manifold_test (Manifold): The manifold to obtain errors for

    Returns:
        metric_err: An error estimate between a sampling estimate of metric
                    and manifold_test.metric()
    """
    D = manifold_test(params)
    metric_est = sample_metric(D, n_mc_samples=10000)
    metric_true = D.metric()

    # Normalize by the norm of the true metric
    metric_err = np.linalg.norm((metric_est - metric_true)) / np.linalg.norm(
        metric_true
    )
    return metric_err


def estimate_crps_metric(params: np.ndarray, dist, lower=-np.inf, to_y=None):
    """
    Args:
        params: Parameters to compute the metric at
        dist (Distn): The distribution, which must have a cdf method
        lower: Lower limit of the variable that the CRPS integrates over
        to_y: Maps that variable to the outcome, if the two differ

    Returns:
        The CRPS metric 2 * integral of grad F grad F^T (Dawid, 2007), with
        grad F from finite differences of the cdf
    """
    h = 1e-6
    steps = h * np.eye(len(params))[:, :, np.newaxis]

    def integrand(z, i, j):
        # to_y can overflow to inf in the far tail, where the cdf is 1
        with np.errstate(over="ignore"):
            y = z if to_y is None else to_y(z)
        grad = [
            (dist(params + step).cdf(y) - dist(params - step).cdf(y)).item() / (2 * h)
            for step in steps
        ]
        return grad[i] * grad[j]

    metric = np.zeros((len(params), len(params)))
    for i in range(len(params)):
        for j in range(len(params)):
            metric[i, j] = 2 * quad(integrand, lower, np.inf, args=(i, j))[0]
    return metric


def idfn(dist_score: DistScore):
    dist, score = dist_score
    return dist.__name__ + "_" + score.__name__


# test_dists_metric checks the LogScore metric (the Fisher information), and
# test_crps_metric checks the CRPScore metrics
TEST_METRIC: List[DistScore] = [
    (Normal, LogScore),
    (NormalFixedVar, LogScore),
    (NormalFixedMean, LogScore),
    (HalfNormal, LogScore),
    (TFixedDfFixedVar, LogScore),
    (Laplace, LogScore),
    (TFixedDf, LogScore),
    (T, LogScore),
    (Cauchy, LogScore),
    (Poisson, LogScore),
    (Gamma, LogScore),
    (Weibull, LogScore),
    (Beta, LogScore),
    (BetaBernoulli, LogScore),
] + [(MultivariateNormal(i), LogScore) for i in range(2, 5)]
# Fill in the dist, score pair to test the gradient
# Tests all in TEST_METRIC by default
TEST_GRAD: List[DistScore] = TEST_METRIC + [
    (Laplace, CRPScore),
    (LogitNormal, LogScore),
    (BetaBinomial, LogScore),
    (BetaBinomialEstN, LogScore),
    (NegativeBinomial, LogScore),
    (Normal, CRPScore),
]

# Each case gives a distribution with a CRPScore and the range and change of
# variable for its CRPS integral. The LogNormal CRPS is computed on log(T).
TEST_CRPS_METRIC = [
    (Normal, -np.inf, None),
    (NormalFixedMean, -np.inf, None),
    (NormalFixedVar, -np.inf, None),
    (Laplace, -np.inf, None),
    (Exponential, 0, None),
    (LogNormal, -np.inf, np.exp),
]


@pytest.mark.parametrize(
    "dist,lower,to_y",
    TEST_CRPS_METRIC,
    ids=[case[0].__name__ for case in TEST_CRPS_METRIC],
)
def test_crps_metric(dist, lower, to_y):
    # the scale is away from 1, so a metric off by a factor of scale fails
    params = np.array([[0.3], [0.7]])[-dist.n_params :]
    # survival distributions only implement censored scores
    if hasattr(dist, "censored_scores"):
        score_dist = dist.uncensor(CRPScore)
    else:
        score_dist = dist
    metric = manifold(CRPScore, score_dist)(params).metric()[0]
    expected = estimate_crps_metric(params, dist, lower, to_y)
    np.testing.assert_allclose(metric, expected, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("dist_score_pair", TEST_GRAD, ids=idfn)
def test_dists_grad(dist_score_pair: DistScore):
    # Set seed as this test involves randomness
    # All errors around 1e-5 mark
    np.random.seed(9)
    dist, score = dist_score_pair
    params = np.random.rand(dist.n_params, 1)
    manifold_test = manifold(score, dist)
    grad_err = estimate_grad_err(params, manifold_test)
    assert grad_err < 1e-3


TEST_CENSORED_GRAD: List[DistScore] = [
    (Exponential, LogScore),
    (Exponential, CRPScore),
    (LogNormal, LogScore),
    (LogNormal, CRPScore),
]


@pytest.mark.parametrize("event", [True, False])
@pytest.mark.parametrize("dist_score_pair", TEST_CENSORED_GRAD, ids=idfn)
def test_censored_dists_grad(dist_score_pair: DistScore, event: bool):
    np.random.seed(9)
    dist, score = dist_score_pair
    params = np.random.rand(dist.n_params, 1)
    manifold_test = manifold(score, SurvivalDistnClass(dist))
    y = Y_from_censored(np.array([1.3]), np.array([event]))

    grad = lambda x: manifold_test(x.reshape(-1, 1)).score(y)
    grad_approx = approx_fprime(params.flatten(), grad, 1e-6)
    grad_true = manifold_test(params).d_score(y)
    assert np.linalg.norm(grad_approx - grad_true) / dist.n_params < 1e-3


@pytest.mark.parametrize("event", [True, False])
def test_exponential_crps_censoring(event: bool):
    scale, time = 1.7, 0.8
    manifold_test = manifold(CRPScore, SurvivalDistnClass(Exponential))
    y = Y_from_censored(np.array([time]), np.array([event]))

    cdf = lambda z: 1 - np.exp(-z / scale)
    # a censored observation only scores the CDF up to the censoring time
    expected = quad(lambda z: cdf(z) ** 2, 0, time)[0]
    if event:
        expected += quad(lambda z: (1 - cdf(z)) ** 2, time, np.inf)[0]
    assert np.allclose(manifold_test(np.log([[scale]])).score(y), expected)


@pytest.mark.parametrize("df", [1.5, 3.0, 30.0, 500.0])
def test_t_metric(df):
    # E[s s^T] by quadrature, for the score s of loc, log scale and log df.
    # The information for log df falls like 1 / df^2, so the test runs up to
    # a large df below the cap
    params = np.array([[0.3], [np.log(1.7)], [np.log(df)]])
    D = manifold(LogScore, T)(params)

    def integrand(y, i, j):
        s = D.d_score(np.array([y]))[0]
        return s[i] * s[j] * D.dist.pdf(y)[0]

    expected = np.array(
        [
            [quad(integrand, -np.inf, np.inf, args=(i, j))[0] for j in range(3)]
            for i in range(3)
        ]
    )
    np.testing.assert_allclose(D.metric()[0], expected, rtol=1e-6, atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("dist_score_pair", TEST_METRIC, ids=idfn)
@pytest.mark.parametrize("seed", [18])
def test_dists_metric(dist_score_pair: DistScore, seed: int):
    # Set seed as this test involves randomness
    # Note if this test fails on a new distribution
    # There is a chance it is due to randomness
    np.random.seed(seed)
    dist, score = dist_score_pair
    params = np.random.rand(dist.n_params, 1)
    manifold_test = manifold(LogScore, dist)
    FI_err = estimate_metric_err(params, manifold_test)
    assert FI_err < 1e-1


@pytest.mark.parametrize("dist", [Exponential, LogNormal])
@pytest.mark.parametrize("event", [False, True])
def test_survival_logscore_tails(dist, event):  # pylint: disable=too-many-locals
    if dist is Exponential:
        params = np.log([[1.7, 1.7, 1.7, 1.7]])
        time = 1.7 * np.array([0.2, 5, 30, 1000])
        scipy_dist = expon(scale=1.7)
        expected_grad = (event - time / 1.7)[:, None]
    else:
        loc, scale = 0.3, 1.7
        z = np.array([0.2, 5, 10, 40])
        time = np.exp(loc + scale * z)
        params = np.repeat([[loc], [np.log(scale)]], len(z), axis=1)
        scipy_dist = lognorm(s=scale, scale=np.exp(loc))
        # erfcx gives the normal inverse Mills ratio without subtracting a CDF.
        mills = np.sqrt(2 / np.pi) / scipy.special.erfcx(  # pylint: disable=no-member
            z / np.sqrt(2)
        )
        if event:
            expected_grad = np.column_stack((-z / scale, 1 - z**2))
        else:
            expected_grad = np.column_stack((-mills / scale, -z * mills))

    y = Y_from_censored(time, np.full(len(time), event))
    score_dist = manifold(LogScore, SurvivalDistnClass(dist))
    obj = score_dist(params)
    expected_score = -(scipy_dist.logpdf(time) if event else scipy_dist.logsf(time))
    np.testing.assert_allclose(obj.score(y), expected_score, rtol=1e-12)
    np.testing.assert_allclose(obj.d_score(y), expected_grad, rtol=1e-11)

    for i in range(dist.n_params):
        step = np.zeros_like(params)
        step[i] = 1e-5
        numerical = (
            score_dist(params + step).score(y) - score_dist(params - step).score(y)
        ) / 2e-5
        np.testing.assert_allclose(
            obj.d_score(y)[:, i], numerical, rtol=1e-7, atol=1e-7
        )


def test_survival_logscore_mixed_events():
    time = np.array([1.0, 2.0, 1000.0, 1000.0])
    events = np.array([True, False, True, False])
    y = Y_from_censored(time, events)
    for dist, params in [
        (Exponential, np.zeros((1, 4))),
        (LogNormal, np.zeros((2, 4))),
    ]:
        score_dist = manifold(LogScore, SurvivalDistnClass(dist))
        combined = score_dist(params)
        for i in range(len(time)):
            single = score_dist(params[:, i : i + 1])
            np.testing.assert_allclose(
                combined.score(y)[i], single.score(y[i : i + 1])[0]
            )
            np.testing.assert_allclose(
                combined.d_score(y)[i], single.d_score(y[i : i + 1])[0]
            )
