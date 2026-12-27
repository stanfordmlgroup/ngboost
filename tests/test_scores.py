import numpy as np
import pytest

from ngboost.scores import Score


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
    assert result.dtype == alone.dtype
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
