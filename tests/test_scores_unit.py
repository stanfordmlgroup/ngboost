import numpy as np
import pytest

from ngboost.scores import Score


def test_natural_gradient_rejects_wrong_dimensions():
    score = Score()
    with pytest.raises(ValueError, match="Expected gradient to be 2D"):
        score._natural_gradient(np.array([1.0, 2.0]), np.eye(2)[None, :, :])
    with pytest.raises(ValueError, match="Expected metric to be 3D"):
        score._natural_gradient(np.ones((2, 2)), np.eye(2))
    with pytest.raises(ValueError, match="Metric shape"):
        score._natural_gradient(np.ones((2, 2)), np.tile(np.eye(2), (3, 1, 1)))
    with pytest.raises(ValueError, match="Metric shape"):
        score._natural_gradient(np.ones((2, 2)), np.tile(np.eye(3), (2, 1, 1)))


def test_natural_gradient_solves_nonsingular_metric():
    score = Score()
    grad = np.array([[1.0, 2.0], [3.0, 4.0]])
    metric = np.tile(np.array([[2.0, 0.0], [0.0, 4.0]]), (2, 1, 1))
    result = score._natural_gradient(grad, metric)
    np.testing.assert_allclose(result, grad / np.array([2.0, 4.0]))


def test_natural_gradient_falls_back_to_pinv_for_singular_metric():
    score = Score()
    grad = np.array([[2.0, 3.0], [4.0, 5.0]])
    singular = np.array([[1.0, 0.0], [0.0, 0.0]])
    identity = np.eye(2)
    metric = np.stack([singular, identity])
    result = score._natural_gradient(grad, metric)
    expected = np.stack([np.linalg.pinv(singular) @ grad[0], identity @ grad[1]])
    np.testing.assert_allclose(result, expected)
    assert result.shape == grad.shape

