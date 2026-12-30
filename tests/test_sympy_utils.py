# pylint: disable=protected-access
import numpy as np
import pytest
import sympy as sp
import sympy.stats as symstats
from scipy.stats import norm

from ngboost.distns.sympy_utils import (
    _density_from_piecewise,
    _extract_neglog_sum_terms,
    make_distribution,
    make_sympy_log_score,
)
from ngboost.manifold import manifold
from ngboost.scores import LogScore

_m1, _m2 = sp.symbols("m1 m2", real=True)
_s = sp.symbols("s", positive=True)
_y = sp.symbols("y", real=True)
_p = sp.symbols("p", positive=True)


def _normal_pdf(mean):
    return sp.exp(-((_y - mean) ** 2) / (2 * _s**2)) / (sp.sqrt(2 * sp.pi) * _s)


# a two-component Normal mixture with fixed weights 0.3 and 0.7
_MIX_EXPR = -sp.log(
    sp.Rational(3, 10) * _normal_pdf(_m1) + sp.Rational(7, 10) * _normal_pdf(_m2)
)
NormalMixture = make_distribution(
    params=[(_m1, False), (_m2, False), (_s, True)],
    y=_y,
    score_expr=_MIX_EXPR,
    name="NormalMixture",
)
# internal params for two rows: means (-1, 2) and (0, 3), scales 0.5 and 1.5
MIX_PARAMS = np.array([[-1.0, 0.0], [2.0, 3.0], [np.log(0.5), np.log(1.5)]])


def _mixture_score(params, Y):
    return manifold(LogScore, NormalMixture)(params).score(Y)


def _expected_mixture_score(params, Y):
    scale = np.exp(params[2])
    return -np.logaddexp(
        np.log(0.3) + norm.logpdf(Y, params[0], scale),
        np.log(0.7) + norm.logpdf(Y, params[1], scale),
    )


def test_mixture_score_is_detected_as_a_sum():
    terms = _extract_neglog_sum_terms(_MIX_EXPR)
    assert terms is not None and len(terms) == 2
    # a single density has no sum inside the log
    assert _extract_neglog_sum_terms(-sp.log(_normal_pdf(_m1))) is None


@pytest.mark.parametrize("Y", [[0.3, 2.5], [-4.0, 8.0]])
def test_mixture_score_matches_scipy(Y):
    Y = np.array(Y)
    np.testing.assert_allclose(
        _mixture_score(MIX_PARAMS, Y),
        _expected_mixture_score(MIX_PARAMS, Y),
        rtol=1e-10,
    )


def test_mixture_score_stays_finite_far_in_the_tails():
    # both densities underflow to 0 at y = 60, so a direct -log(sum) is inf
    Y = np.array([60.0, -60.0])
    score = _mixture_score(MIX_PARAMS, Y)
    assert np.all(np.isfinite(score))
    np.testing.assert_allclose(
        score, _expected_mixture_score(MIX_PARAMS, Y), rtol=1e-10
    )


@pytest.mark.parametrize("Y", [[0.3, 2.5], [60.0, -60.0]])
def test_mixture_gradient_matches_finite_differences(Y):
    Y = np.array(Y)
    grad = manifold(LogScore, NormalMixture)(MIX_PARAMS).d_score(Y)
    eps = 1e-6
    numeric = np.zeros_like(grad)
    for j in range(MIX_PARAMS.shape[0]):
        step = np.zeros_like(MIX_PARAMS)
        step[j] = eps
        numeric[:, j] = (
            _mixture_score(MIX_PARAMS + step, Y) - _mixture_score(MIX_PARAMS - step, Y)
        ) / (2 * eps)
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-6)


def test_sample_without_scipy_or_sample_fn_raises():
    with pytest.raises(NotImplementedError, match="requires scipy_dist_cls"):
        NormalMixture(MIX_PARAMS).sample(3)


def test_density_from_piecewise():
    bernoulli = sp.Piecewise((_p, sp.Eq(_y, 1)), (1 - _p, sp.Eq(_y, 0)), (0, True))
    assert _density_from_piecewise(bernoulli, _y) == _p**_y * (1 - _p) ** (1 - _y)
    # other supports have no smooth form
    other = sp.Piecewise((_p, sp.Eq(_y, 1)), (1 - _p, sp.Eq(_y, 2)), (0, True))
    assert _density_from_piecewise(other, _y) is None
    # an expression that is not Piecewise is returned as it is
    assert _density_from_piecewise(_p * _y, _y) == _p * _y


def test_make_sympy_log_score_needs_an_expression_or_a_distribution():
    with pytest.raises(ValueError, match="At least one of score_expr or sympy_dist"):
        make_sympy_log_score(params=[(_p, True)], y=_y)


def test_make_sympy_log_score_rejects_piecewise_it_cannot_smooth():
    with pytest.raises(ValueError, match="Cannot auto-derive score"):
        make_sympy_log_score(params=[(_p, True)], y=_y, sympy_dist=symstats.Die("D", 6))


_BERNOULLI_EXPR = -(_y * sp.log(_p) + (1 - _y) * sp.log(1 - _p))


def test_classification_rejects_scipy_dist_cls():
    with pytest.raises(ValueError, match="mutually exclusive"):
        make_distribution(
            params=[(_p, False)],
            y=_y,
            score_expr=_BERNOULLI_EXPR,
            class_prob_exprs=[1 - _p, _p],
            scipy_dist_cls=object,
        )


def test_classification_needs_two_classes():
    with pytest.raises(ValueError, match="at least 2 expressions"):
        make_distribution(
            params=[(_p, False)],
            y=_y,
            score_expr=_BERNOULLI_EXPR,
            class_prob_exprs=[_p],
        )


@pytest.mark.parametrize(
    "class_prob_exprs,p,message",
    [
        ([1 - _p, _p], np.nan, "non-finite"),
        ([1 - _p, _p], 1.5, "negative"),
        ([0 * _p, 0 * _p], 0.5, "row sum must be positive"),
    ],
    ids=["nan", "negative", "zero_sum"],
)
def test_class_probs_checks_its_values(class_prob_exprs, p, message):
    dist_cls = make_distribution(
        params=[(_p, False)],
        y=_y,
        score_expr=_BERNOULLI_EXPR,
        class_prob_exprs=class_prob_exprs,
        name="CheckedBernoulli",
    )
    with pytest.raises(ValueError, match=message):
        dist_cls(np.array([[p]])).class_probs()
