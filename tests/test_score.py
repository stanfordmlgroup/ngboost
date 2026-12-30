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


class FixedScore(Score):
    def __init__(self, gradients, metrics):
        self.gradients = gradients
        self.metrics = metrics

    def d_score(self, _Y):
        return self.gradients

    def metric(self):
        return self.metrics


@pytest.mark.parametrize(
    "dtype, metric_dtype",
    [
        (np.int64, np.float64),
        (np.int16, np.float32),
        (np.float32, np.float64),
        (np.float64, np.float64),
        (np.float32, np.float32),
    ],
)
def test_singular_metric_preserves_natural_gradients(dtype, metric_dtype):
    # One singular sample puts the entire batch on the fallback path.
    gradients = np.array([[1, 2], [3, 1]], dtype=dtype)
    metrics = np.array([[[3, 0], [0, 3]], [[1, 1], [1, 1]]], dtype=metric_dtype)
    result = FixedScore(gradients, metrics).grad(None)

    # The second system reduces to x + y = 2 in least squares.
    np.testing.assert_allclose(result, [[1 / 3, 2 / 3], [1, 1]], rtol=1e-6)
    alone = FixedScore(gradients[:1], metrics[:1]).grad(None)
    np.testing.assert_array_equal(result[:1], alone)


@pytest.mark.parametrize(
    "gradient_shape, metric_shape, message",
    [
        ((3,), (3, 1, 1), "gradient to be 2D"),
        ((3, 2), (2, 2), "metric to be 3D"),
        ((3, 2), (4, 2, 2), "Expected metric shape to align"),
        ((3, 2), (3, 1, 2), "Expected trailing metric dimensions"),
    ],
)
def test_natural_gradient_shape_errors(gradient_shape, metric_shape, message):
    score = FixedScore(np.zeros(gradient_shape), np.zeros(metric_shape))
    with pytest.raises(ValueError, match=message):
        score.grad(None)


def test_transposed_gradient_has_one_row_per_sample():
    gradients = np.array([[2.0, 6.0, 9.0], [4.0, 3.0, 6.0]])
    metrics = np.array([2 * np.eye(2), 3 * np.eye(2), 3 * np.eye(2)])
    result = FixedScore(gradients, metrics).grad(None)
    np.testing.assert_allclose(result, [[1, 2], [2, 1], [3, 2]])
