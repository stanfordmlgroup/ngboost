"""The NGBoost categorial distribution and scores"""

# pylint: disable=invalid-unary-operand-type, unused-argument
import numpy as np
import scipy as sp

from ngboost.distns.distn import ClassificationDistn
from ngboost.scores import CRPScore, LogScore


class CategoricalLogScore(LogScore):
    def score(self, Y):
        probs = self.probs[Y, np.arange(len(Y))]
        # Softmax can round tiny probabilities to zero or lose precision
        # before they reach zero. Recompute only those rows in log space.
        tiny = probs < np.finfo(probs.dtype).tiny
        log_probs = np.empty_like(probs)
        np.log(probs, out=log_probs, where=~tiny)
        if np.any(tiny):
            tail = sp.special.log_softmax(self.logits[:, tiny], axis=0)
            log_probs[tiny] = tail[np.asarray(Y)[tiny], np.arange(tail.shape[1])]
        return -log_probs

    def d_score(self, Y):
        return (self.probs.T - np.eye(self.K_)[Y])[:, 1 : self.K_]

    def metric(self):
        FI = -np.einsum(
            "ji,ki->ijk", self.probs[1 : self.K_, :], self.probs[1 : self.K_, :]
        )
        d = np.einsum("jii->ij", FI)
        d[:] += self.probs[1 : self.K_, :]
        return FI

    # a test:
    # if k==j:
    #     a= FI[i,j,k] == self.probs[k,i] - self.probs[k,i]*self.probs[j,i]
    # else:
    #     a= FI[i,j,k] == -self.probs[k,i]*self.probs[j,i]
    # a


class CategoricalCRPScore(CRPScore):
    def score(self, Y):
        return np.sum((self.probs - np.eye(self.K_)[Y]) ** 2, axis=1)

    def d_score(self, Y):
        return None

    def metric(self):
        return None


def k_categorical(K):
    """
    Factory function that generates classes for K-class categorical distributions for NGBoost

    This distribution has both LogScore and CRPScore implemented for it.
    """

    class Categorical(ClassificationDistn):

        scores = [CategoricalLogScore]
        problem_type = "classification"
        n_params = K - 1
        n_classes = K
        K_ = K

        def __init__(self, params):
            super().__init__(params)
            # params is (K - 1) x N, or has only the first axis for one row (dist[0])
            self.logits = np.zeros((K,) + params.shape[1:])
            self.logits[1:K] = params  # default the 0th class logits to 0
            self.probs = sp.special.softmax(self.logits, axis=0)
            # self.dist = dist(n=1, p=self.probs)
            # scipy doesn't allow vectorized multinomial (!?!?)
            # why allow vectorized versions of the others?
            # this makes me want to refactor all the other code to use lists
            # of distributions, would be more readable imo

        def fit(Y, sample_weight=None):
            _, inverse, n = np.unique(Y, return_inverse=True, return_counts=True)
            if sample_weight is not None:
                # a class with no weight must not give an infinite initial parameter
                n = np.maximum(
                    np.bincount(inverse, weights=sample_weight), np.finfo(float).eps
                )
            p = n / n.sum()
            return np.log(p[1:K]) - np.log(p[0])
            # https://math.stackexchange.com/questions/2786600/invert-the-softmax-function

        def sample1(self):  # this is just a helper for sample()
            cum_p = np.cumsum(self.probs, axis=0)[0:-1]
            interval = cum_p < np.random.random(self.probs.shape[1:])
            return np.sum(interval, axis=0)

        def sample(self, m):
            return np.array([self.sample1() for i in range(m)])

        def class_probs(self):  # required for any ClassificationDistn
            return self.probs.T

        @property
        def params(self):
            # pylint: disable=unnecessary-comprehension
            names = [f"p{j}" for j in range(self.n_params + 1)]
            return {name: p for name, p in zip(names, self.probs)}

    return Categorical


Bernoulli = k_categorical(2)
