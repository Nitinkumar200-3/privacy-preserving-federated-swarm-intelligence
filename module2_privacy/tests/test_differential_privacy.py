
import numpy as np
import pytest

from module2_privacy.differential_privacy import (
    clip_gradients,
    calculate_noise_scale,
    add_gaussian_noise
)


def test_gradient_clipping():
    gradients = np.array([0.5, 1.0, 1.5])

    clipped = clip_gradients(gradients, 1.0)

    assert np.linalg.norm(clipped) <= 1.0 + 1e-10


def test_small_gradient_remains_unchanged():
    gradients = np.array([0.1, 0.2])

    clipped = clip_gradients(gradients, 1.0)

    np.testing.assert_allclose(clipped, gradients)


def test_noise_scale_is_positive():
    sigma = calculate_noise_scale(
        max_norm=1.0,
        epsilon=1.0,
        delta=1e-5
    )

    assert sigma > 0


def test_gaussian_noise_output():
    gradients = np.array([0.2, 0.4, 0.6])

    noisy, sigma = add_gaussian_noise(
        gradients,
        max_norm=1.0,
        epsilon=1.0,
        delta=1e-5,
        random_generator=np.random.default_rng(42)
    )

    assert noisy.shape == gradients.shape
    assert sigma > 0
    assert np.all(np.isfinite(noisy))


def test_invalid_epsilon():
    with pytest.raises(ValueError):
        calculate_noise_scale(1.0, 0, 1e-5)


def test_invalid_delta():
    with pytest.raises(ValueError):
        calculate_noise_scale(1.0, 1.0, 1.0)
