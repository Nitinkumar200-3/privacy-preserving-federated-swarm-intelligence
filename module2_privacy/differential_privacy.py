
"""
Module 2: Differential Privacy

Implements L2 gradient clipping and Gaussian
noise addition for federated model updates.
"""

import numpy as np
import math


def clip_gradients(gradients, max_norm):
    """
    Clip gradients using the L2 norm.

    Args:
        gradients: Model update or gradient array.
        max_norm: Maximum permitted L2 norm.

    Returns:
        Clipped gradient array.
    """

    gradients = np.asarray(gradients, dtype=float)

    if gradients.size == 0:
        raise ValueError("Gradients cannot be empty.")

    if not np.all(np.isfinite(gradients)):
        raise ValueError("Gradients must contain finite values.")

    if not np.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("max_norm must be positive and finite.")

    gradient_norm = np.linalg.norm(gradients)

    if gradient_norm > max_norm:
        gradients = gradients * (max_norm / gradient_norm)

    return gradients


def calculate_noise_scale(
    max_norm,
    epsilon,
    delta,
    sensitivity=None
):
    """
    Calculate Gaussian noise standard deviation.

    Uses the classical Gaussian mechanism calibration
    as a basic prototype, not a privacy accountant.
    """

    if not np.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("max_norm must be positive.")

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1.")

    if sensitivity is None:
        sensitivity = max_norm

    if not np.isfinite(sensitivity) or sensitivity <= 0:
        raise ValueError("sensitivity must be positive.")

    sigma = (
        sensitivity
        * math.sqrt(2 * math.log(1.25 / delta))
        / epsilon
    )

    return sigma


def add_gaussian_noise(
    gradients,
    max_norm,
    epsilon,
    delta,
    sensitivity=None,
    random_generator=None
):
    """
    Clip gradients and add Gaussian noise.

    Returns:
        Noisy gradients and noise standard deviation.
    """

    clipped_gradients = clip_gradients(
        gradients,
        max_norm
    )

    sigma = calculate_noise_scale(
        max_norm,
        epsilon,
        delta,
        sensitivity
    )

    if random_generator is None:
        random_generator = np.random.default_rng()

    noise = random_generator.normal(
        loc=0.0,
        scale=sigma,
        size=clipped_gradients.shape
    )

    noisy_gradients = clipped_gradients + noise

    return noisy_gradients, sigma


if __name__ == "__main__":

    sample_gradients = np.array([0.5, 1.0, 1.5])

    epsilon = 1.0
    delta = 1e-5
    max_norm = 1.0

    clipped = clip_gradients(
        sample_gradients,
        max_norm
    )

    noisy, sigma = add_gaussian_noise(
        sample_gradients,
        max_norm,
        epsilon,
        delta
    )

    print("Original Gradients:", sample_gradients)
    print("Clipped Gradients:", clipped)
    print("Clipped L2 Norm:", np.linalg.norm(clipped))
    print("Noise Standard Deviation:", sigma)
    print("Privacy-Protected Gradients:", noisy)
