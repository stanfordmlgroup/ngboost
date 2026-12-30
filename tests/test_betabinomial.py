import numpy as np

from ngboost.distns.betabinomial import BetaBinomial, BetaBinomialEstN


def test_betabinomial_fit_sample_mean():
    Y = np.array([0, 1, 2, 3, 2, 1, 0, 4, 2, 3, 1, 2], dtype=float)

    theta = BetaBinomial.fit(Y)
    assert theta.shape == (2,)
    assert np.all(np.isfinite(theta))

    dist = BetaBinomial(theta.reshape(-1, 1))
    assert set(dist.params) == {"alpha", "beta", "n"}
    samples = dist.sample(5)
    assert samples.shape == (5,)
    assert np.all((samples >= 0) & (samples <= 1))
    means = dist.mean()
    assert means.shape == (1,)
    assert np.all((means >= 0) & (means <= 1))


def test_betabinomial_estn_fit_sample_mean():
    Y = np.array([0, 1, 2, 3, 2, 1, 0, 4, 2, 3, 1, 2], dtype=float)

    theta = BetaBinomialEstN.fit(Y)
    assert theta.shape == (3,)
    assert np.all(np.isfinite(theta))
    assert np.exp(theta[2]) > Y.max()

    dist = BetaBinomialEstN(theta.reshape(-1, 1))
    assert set(dist.params) == {"alpha", "beta", "n"}
    samples = dist.sample(5)
    assert samples.shape == (5,)
    assert np.all((samples >= 0) & (samples <= np.floor(dist.params["n"]).astype(int)))
    means = dist.mean()
    assert means.shape == (1,)
    assert np.all(means >= 0)

