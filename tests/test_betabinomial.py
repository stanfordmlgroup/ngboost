# pylint: disable=no-member,protected-access
import numpy as np
import pytest
from scipy.stats import betabinom

from ngboost import NGBRegressor
from ngboost.distns import BetaBinomial, BetaBinomialEstN
from ngboost.manifold import manifold
from ngboost.scores import LogScore

# (alpha, beta, n): below and above 1, symmetric and skewed, small and large n
CASES = [(0.5, 0.5, 1), (2.0, 5.0, 10), (0.3, 3.0, 25), (40.0, 10.0, 100)]


def _params(alpha, beta, rows=3):
    return np.array([np.full(rows, np.log(alpha)), np.full(rows, np.log(beta))])


def _params_estn(alpha, beta, n, rows=3):
    return np.vstack([_params(alpha, beta, rows), np.full(rows, np.log(n))])


@pytest.mark.parametrize("alpha,beta,n", CASES)
def test_score_matches_scipy_logpmf(alpha, beta, n):
    y = np.array([0, n // 2, n])
    dist = manifold(LogScore, BetaBinomial)(_params(alpha, beta), n=n)
    np.testing.assert_allclose(
        dist.score(y), -betabinom.logpmf(y, n, alpha, beta), rtol=1e-10
    )


@pytest.mark.parametrize("alpha,beta,n", CASES)
def test_estn_score_matches_scipy_logpmf(alpha, beta, n):
    y = np.array([0, n // 2, n])
    dist = manifold(LogScore, BetaBinomialEstN)(_params_estn(alpha, beta, n))
    np.testing.assert_allclose(
        dist.score(y), -betabinom.logpmf(y, n, alpha, beta), rtol=1e-8
    )


@pytest.mark.parametrize("alpha,beta,n", CASES)
def test_mean_matches_scipy(alpha, beta, n):
    expected = betabinom(n, alpha, beta).mean()
    np.testing.assert_allclose(
        BetaBinomial(_params(alpha, beta), n=n).mean(), expected, rtol=1e-12
    )
    np.testing.assert_allclose(
        BetaBinomialEstN(_params_estn(alpha, beta, n)).mean(), expected, rtol=1e-10
    )


def test_n_defaults_to_one_and_survives_slicing():
    assert BetaBinomial(_params(2.0, 5.0)).n == 1
    dist = BetaBinomial(_params(2.0, 5.0, rows=5), n=10)
    part = dist[1:3]
    assert part.n == 10
    np.testing.assert_allclose(part.mean(), dist.mean()[1:3])


@pytest.mark.parametrize("alpha,beta,n", [(2.0, 5.0, 10), (0.8, 1.5, 30)])
def test_fit_recovers_parameters(alpha, beta, n):
    Y = betabinom(n, alpha, beta).rvs(200_000, random_state=0)
    fitted = np.exp(BetaBinomial.fit(Y, n=n))
    # method of moments on 200k draws is within a few percent
    np.testing.assert_allclose(fitted, [alpha, beta], rtol=0.05)


def test_fit_with_n_one_uses_fixed_overdispersion():
    # with one trial the variance says nothing about overdispersion,
    # so rho is 0.5 and alpha + beta is 1
    Y = np.array([0, 0, 0, 1])
    alpha, beta = np.exp(BetaBinomial.fit(Y))
    np.testing.assert_allclose([alpha, beta], [0.25, 0.75])


def test_fit_clips_extreme_data():
    # all zeros: p_hat is clipped to 0.01 and rho to 0.01
    alpha, beta = np.exp(BetaBinomial.fit(np.zeros(50), n=10))
    np.testing.assert_allclose([alpha, beta], [0.01 * 99, 0.99 * 99])
    assert np.all(np.isfinite([alpha, beta]))


def test_estn_fit_starts_n_above_observed_counts():
    Y = np.array([0, 1, 2, 2, 3])
    log_alpha, log_beta, log_n = BetaBinomialEstN.fit(Y)
    # n starts at max(2 * max(Y), max(Y) + 10)
    np.testing.assert_allclose(np.exp(log_n), 13)
    assert np.all(np.isfinite([log_alpha, log_beta]))

    Y = np.array([0, 40, 50])
    assert np.exp(BetaBinomialEstN.fit(Y)[2]) == pytest.approx(100)


def test_sample_is_in_range_and_has_the_right_mean():
    np.random.seed(0)
    alpha, beta, n = 2.0, 5.0, 10
    draws = BetaBinomial(_params(alpha, beta, rows=2), n=n).sample(20_000)
    assert draws.shape == (20_000, 2)
    assert np.all((draws >= 0) & (draws <= n))
    assert np.all(draws == np.round(draws))
    sd = betabinom(n, alpha, beta).std()
    np.testing.assert_allclose(
        draws.mean(axis=0), n * alpha / (alpha + beta), atol=5 * sd / np.sqrt(20_000)
    )


def test_estn_sample_stays_at_or_below_n():
    np.random.seed(1)
    # n = 7.6 is floored to 7, so no draw is above n
    draws = BetaBinomialEstN(_params_estn(5.0, 1.0, 7.6, rows=2)).sample(2_000)
    assert draws.shape == (2_000, 2)
    assert draws.max() <= 7


class BetaBinomial20(BetaBinomial):
    """The subclass pattern from docs/sympy_distributions.md."""

    def __init__(self, params):
        super().__init__(params, n=20)

    @staticmethod
    def fit(Y):
        return BetaBinomial.fit(Y, n=20)


def test_fixed_n_subclass_trains_with_ngbregressor():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    p = 1 / (1 + np.exp(-X[:, 0]))
    Y = rng.binomial(20, rng.beta(10 * p, 10 * (1 - p)))
    ngb = NGBRegressor(Dist=BetaBinomial20, n_estimators=50, verbose=False)
    ngb.fit(X, Y)
    dist = ngb.pred_dist(X)
    assert dist.n == 20
    preds = ngb.predict(X)
    assert np.all((preds >= 0) & (preds <= 20))
    # the model follows the signal in X[:, 0]
    assert np.corrcoef(preds, p)[0, 1] > 0.8
