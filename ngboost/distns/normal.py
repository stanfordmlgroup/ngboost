"""The NGBoost Normal distribution and scores"""

import numpy as np
import scipy as sp
from scipy.stats import norm as dist

from ngboost.distns.distn import RegressionDistn, deprecated_var
from ngboost.scores import CRPScore, LogScore


class NormalLogScore(LogScore):
    def score(self, Y):
        return -self.dist.logpdf(Y)

    def d_score(self, Y):
        D = np.zeros((len(Y), 2))
        D[:, 0] = (self.loc - Y) / self._var
        D[:, 1] = 1 - ((self.loc - Y) ** 2) / self._var
        return D

    def metric(self):
        FI = np.zeros((self._var.shape[0], 2, 2))
        FI[:, 0, 0] = 1 / self._var
        FI[:, 1, 1] = 2
        return FI


class NormalCRPScore(CRPScore):
    def score(self, Y):
        Z = (Y - self.loc) / self.scale
        return self.scale * (
            Z * (2 * sp.stats.norm.cdf(Z) - 1)
            + 2 * sp.stats.norm.pdf(Z)
            - 1 / np.sqrt(np.pi)
        )

    def d_score(self, Y):
        Z = (Y - self.loc) / self.scale
        D = np.zeros((len(Y), 2))
        D[:, 0] = -(2 * sp.stats.norm.cdf(Z) - 1)
        D[:, 1] = self.score(Y) + (Y - self.loc) * D[:, 0]
        return D

    def metric(self):
        I = np.c_[
            2 * np.ones_like(self._var),
            np.zeros_like(self._var),
            np.zeros_like(self._var),
            self._var,
        ]
        I = I.reshape((self._var.shape[0], 2, 2))
        # 2 * integral of grad F grad F^T, which scales like 1 / scale
        I = 1 / (2 * np.sqrt(np.pi) * self.scale[:, np.newaxis, np.newaxis]) * I
        return I


class Normal(RegressionDistn):
    """
    Implements the normal distribution for NGBoost.

    The normal distribution has two parameters, loc and scale, which are
    the mean and standard deviation, respectively.
    This distribution has both LogScore and CRPScore implemented for it.
    """

    n_params = 2
    scores = [NormalLogScore, NormalCRPScore]
    var = deprecated_var()

    def __init__(self, params):
        super().__init__(params)
        self.loc = params[0]
        self.scale = np.exp(params[1])
        self._var = self.scale**2
        self.dist = dist(loc=self.loc, scale=self.scale)

    def fit(Y, sample_weight=None):
        if sample_weight is None:
            m, s = sp.stats.norm.fit(Y)
        else:
            m = np.average(Y, weights=sample_weight)
            s = np.sqrt(np.average((Y - m) ** 2, weights=sample_weight))
        return np.array([m, np.log(s)])

    def sample(self, m):
        return np.array([self.rvs(random_state=self.rng) for i in range(m)])

    @property
    def params(self):
        return {"loc": self.loc, "scale": self.scale}


# ### Fixed Variance Normal ###
class NormalFixedVarLogScore(LogScore):
    def score(self, Y):
        return -self.dist.logpdf(Y)

    def d_score(self, Y):
        D = np.zeros((len(Y), 1))
        D[:, 0] = (self.loc - Y) / self._var
        return D

    def metric(self):
        FI = np.zeros((self._var.shape[0], 1, 1))
        FI[:, 0, 0] = 1 / self._var + 1e-5
        return FI


class NormalFixedVarCRPScore(CRPScore):
    def score(self, Y):
        Z = (Y - self.loc) / self.scale
        return self.scale * (
            Z * (2 * sp.stats.norm.cdf(Z) - 1)
            + 2 * sp.stats.norm.pdf(Z)
            - 1 / np.sqrt(np.pi)
        )

    def d_score(self, Y):
        Z = (Y - self.loc) / self.scale
        D = np.zeros((len(Y), 1))
        D[:, 0] = -(2 * sp.stats.norm.cdf(Z) - 1)
        return D

    def metric(self):
        I = np.c_[2 * np.ones_like(self._var)]
        I = I.reshape((self._var.shape[0], 1, 1))
        I = 1 / (2 * np.sqrt(np.pi)) * I
        return I


class NormalFixedVar(Normal):
    """
    Implements the normal distribution with variance=1 for NGBoost.

    The fixed-variance normal distribution has one parameters, loc which is the mean.
    This distribution has both LogScore and CRPScore implemented for it.
    """

    n_params = 1
    scores = [NormalFixedVarLogScore, NormalFixedVarCRPScore]

    # pylint: disable=super-init-not-called
    def __init__(self, params):
        self._params = params
        self.loc = params[0]
        self._var = np.ones_like(self.loc)
        self.scale = np.ones_like(self.loc)
        self.shape = self.loc.shape
        self.dist = dist(loc=self.loc, scale=self.scale)

    def fit(Y, sample_weight=None):
        if sample_weight is not None:
            return np.average(Y, weights=sample_weight)
        m, _ = sp.stats.norm.fit(Y)
        return m


# ### Fixed Mean Normal ###
class NormalFixedMeanLogScore(LogScore):
    def score(self, Y):
        return -self.dist.logpdf(Y)

    def d_score(self, Y):
        D = np.zeros((len(Y), 1))
        D[:, 0] = 1 - ((self.loc - Y) ** 2) / self._var
        return D

    def metric(self):
        FI = np.zeros((self._var.shape[0], 1, 1))
        FI[:, 0, 0] = 2
        return FI


class NormalFixedMeanCRPScore(CRPScore):
    def score(self, Y):
        Z = (Y - self.loc) / self.scale
        return self.scale * (
            Z * (2 * sp.stats.norm.cdf(Z) - 1)
            + 2 * sp.stats.norm.pdf(Z)
            - 1 / np.sqrt(np.pi)
        )

    def d_score(self, Y):
        Z = (Y - self.loc) / self.scale
        D = np.zeros((len(Y), 1))
        D[:, 0] = self.score(Y) + (Y - self.loc) * -1 * (2 * sp.stats.norm.cdf(Z) - 1)
        return D

    def metric(self):
        I = np.c_[self.scale]
        I = I.reshape((self._var.shape[0], 1, 1))
        I = 1 / (2 * np.sqrt(np.pi)) * I
        return I


class NormalFixedMean(Normal):
    """
    Implements the normal distribution with mean=0 for NGBoost.

    The fixed-mean normal distribution has one parameter, scale which is the standard deviation.
    This distribution has both LogScore and CRPScore implemented for it.
    """

    n_params = 1
    scores = [NormalFixedMeanLogScore, NormalFixedMeanCRPScore]

    # pylint: disable=super-init-not-called
    def __init__(self, params):
        self._params = params
        self.loc = np.zeros_like(params[0])
        self.scale = np.exp(params[0])
        self._var = self.scale**2
        self.shape = self.loc.shape
        self.dist = dist(loc=self.loc, scale=self.scale)

    def fit(Y, sample_weight=None):
        if sample_weight is None:
            _, s = sp.stats.norm.fit(Y, floc=0)
        else:
            s = np.sqrt(np.average(Y**2, weights=sample_weight))
        return np.array([np.log(s)])
