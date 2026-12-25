
"""
Module 2: Client-Side Privacy Pipeline

Chains the existing Module 2 components for one client update:

    1. validate      optimization._validate_gradients
    2. clip (L2)     differential_privacy.clip_gradients
    3. noise         differential_privacy.add_gaussian_noise
    4. quantize      optimization.quantize_gradients / dequantize_gradients
    5. sparsify      optimization.top_k_sparsify
    6. CKKS input    flat list of floats for encryption.encrypt_model_weights

No stage is re-implemented here; this module only wires them together
and records what each stage did.

Numerical compatibility
    * Quantization produces integer levels with a per-client scale.
      Different clients have different scales, so levels cannot be
      summed homomorphically. They are DEQUANTIZED (levels * scale)
      before encryption.
    * Top-K is applied to the dequantized values, so every kept value
      is exactly ``level * scale``.
    * Encrypted FedAvg needs vectors of equal length with aligned
      positions, so the CKKS input is the DENSE flattened update (zeros
      at dropped positions). Sparsity reduces the plaintext payload
      (``to_sparse_payload``) but not the CKKS ciphertext size.

Nothing is discarded silently
    ``PipelineResult.residual`` holds everything that was not sent
    (dropped values and quantization error), computed from the NOISY
    update, so it can be kept locally for error feedback without
    re-exposing the pre-noise update.

Privacy note
    The noise uses the classical Gaussian-mechanism calibration in
    ``differential_privacy.py`` for a SINGLE release of a single
    update. There is no privacy accounting across rounds or clients,
    and the classical calibration is only proven for epsilon < 1.
    This pipeline therefore makes NO formal differential privacy claim.
"""

import math
import numbers
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:  # imported as part of the module2_privacy package
    from .differential_privacy import (
        add_gaussian_noise,
        calculate_noise_scale,
        clip_gradients,
    )
    from .encryption import encrypt_model_weights
    from .optimization import (
        _validate_gradients,
        _validate_num_bits,
        _validate_sparsity,
        dequantize_gradients,
        quantize_gradients,
        top_k_sparsify,
    )
except ImportError:  # run from inside module2_privacy/
    from differential_privacy import (
        add_gaussian_noise,
        calculate_noise_scale,
        clip_gradients,
    )
    from encryption import encrypt_model_weights
    from optimization import (
        _validate_gradients,
        _validate_num_bits,
        _validate_sparsity,
        dequantize_gradients,
        quantize_gradients,
        top_k_sparsify,
    )


@dataclass(frozen=True)
class PipelineConfig:
    """
    Settings for ``process_update``.

    Attributes:
        max_norm: L2 clipping bound (also the default DP sensitivity).
        epsilon, delta: Gaussian mechanism parameters. Required when
            ``add_noise`` is True.
        add_noise: apply Gaussian noise after clipping.
        num_bits: quantization bit width (2-32), or None to skip.
        sparsity_ratio: fraction of entries dropped by Top-K, in [0, 1),
            or None to skip sparsification.
    """

    max_norm: float = 1.0
    epsilon: Optional[float] = None
    delta: Optional[float] = None
    add_noise: bool = True
    num_bits: Optional[int] = 8
    sparsity_ratio: Optional[float] = 0.9

    def __post_init__(self):
        if not isinstance(self.add_noise, bool):
            raise TypeError("add_noise must be True or False.")

        if (
            isinstance(self.max_norm, bool)
            or not isinstance(self.max_norm, numbers.Real)
            or not math.isfinite(self.max_norm)
            or self.max_norm <= 0
        ):
            raise ValueError("max_norm must be a positive, finite number.")

        if self.add_noise:
            if self.epsilon is None or self.delta is None:
                raise ValueError(
                    "epsilon and delta are required when add_noise=True."
                )
            # Reuses the DP module's parameter validation.
            calculate_noise_scale(self.max_norm, self.epsilon, self.delta)
            if self.epsilon >= 1:
                warnings.warn(
                    "The classical Gaussian mechanism calibration used here "
                    "is only proven for epsilon < 1; no formal DP guarantee "
                    f"holds for epsilon={self.epsilon}.",
                    UserWarning,
                    stacklevel=3,
                )

        if self.num_bits is not None:
            _validate_num_bits(self.num_bits)

        if self.sparsity_ratio is not None:
            _validate_sparsity(self.sparsity_ratio)


@dataclass
class PipelineResult:
    """
    Output of ``process_update`` for one client.

    Attributes:
        shape: original tensor shape.
        update: final processed update, dense float64, original shape.
            Dropped positions are 0.
        indices: sorted flat indices of the kept entries, or None when
            sparsification was skipped (all positions kept).
        values: kept values in ``indices`` order: integer levels if
            quantized, else float64 values.
        scale: quantization scale, or None when not quantized.
        num_bits: quantization bit width, or None.
        residual: noisy update minus ``update`` (original shape):
            dropped values plus quantization error. Keep it locally.
        noise_std: standard deviation of the added noise (0.0 if none).
        original_norm: L2 norm of the input update before clipping.
        was_clipped: whether clipping changed the update.
    """

    shape: tuple
    update: np.ndarray
    indices: Optional[np.ndarray]
    values: np.ndarray
    scale: Optional[float]
    num_bits: Optional[int]
    residual: np.ndarray
    noise_std: float
    original_norm: float
    was_clipped: bool

    @property
    def num_elements(self):
        return int(self.update.size)

    @property
    def num_kept(self):
        return self.num_elements if self.indices is None else int(self.indices.size)

    @property
    def dense_nbytes(self):
        """Size of the uncompressed update as float64."""
        return self.num_elements * 8

    @property
    def payload_nbytes(self):
        """Size of the compressed payload: indices + values + scale."""
        size = self.values.nbytes
        if self.indices is not None:
            size += self.indices.nbytes
        if self.scale is not None:
            size += 8
        return int(size)

    def to_ckks_input(self):
        """Dense, flattened update as a list of Python floats."""
        return self.update.ravel().tolist()

    def to_sparse_payload(self):
        """
        Compact representation for plaintext transmission:

            {"shape", "indices", "values", "scale", "num_bits"}

        ``indices`` is None when every position is present. Rebuild the
        dense update with ``sparse_payload_to_dense``.
        """
        return {
            "shape": tuple(self.shape),
            "indices": None if self.indices is None else self.indices.copy(),
            "values": self.values.copy(),
            "scale": self.scale,
            "num_bits": self.num_bits,
        }


def sparse_payload_to_dense(payload):
    """
    Rebuild the dense float64 update from ``to_sparse_payload()``.

    Raises:
        ValueError: if the payload is inconsistent with its shape.
    """

    shape = tuple(payload["shape"])
    size = int(np.prod(shape)) if shape else 1
    values = np.asarray(payload["values"])
    scale = payload["scale"]

    if scale is not None:
        values = dequantize_gradients(values, scale)
    else:
        values = values.astype(np.float64)

    indices = payload["indices"]
    if indices is None:
        if values.size != size:
            raise ValueError("Dense payload does not match its shape.")
        return values.reshape(shape)

    indices = np.asarray(indices)
    if indices.size != values.size:
        raise ValueError("Payload indices and values differ in length.")
    if indices.size and (indices.min() < 0 or indices.max() >= size):
        raise ValueError("Payload indices are out of range.")

    dense = np.zeros(size, dtype=np.float64)
    dense[indices.astype(np.int64)] = values
    return dense.reshape(shape)


def _make_rng(rng):
    if rng is None or isinstance(rng, np.random.Generator):
        return rng if rng is not None else np.random.default_rng()
    if isinstance(rng, numbers.Integral) and not isinstance(rng, bool):
        return np.random.default_rng(int(rng))
    raise TypeError("rng must be None, an integer seed or a numpy Generator.")


def process_update(update, config, rng=None):
    """
    Run one client update through the privacy pipeline.

    Args:
        update: numeric array of any shape (the client's model update).
        config: a ``PipelineConfig``.
        rng: None, an integer seed or a ``numpy.random.Generator``.
            Use a seed or Generator for reproducible noise.

    Returns:
        PipelineResult

    Raises:
        TypeError / ValueError: invalid update, config or rng.
    """

    if not isinstance(config, PipelineConfig):
        raise TypeError("config must be a PipelineConfig.")

    # 1. Validate.
    array = _validate_gradients(update)
    shape = array.shape
    generator = _make_rng(rng)
    original_norm = float(np.linalg.norm(array))

    # 2 + 3. Clip, then add noise (add_gaussian_noise clips internally).
    if config.add_noise:
        noisy, noise_std = add_gaussian_noise(
            array,
            config.max_norm,
            config.epsilon,
            config.delta,
            random_generator=generator,
        )
    else:
        noisy, noise_std = clip_gradients(array, config.max_norm), 0.0

    # 4. Quantize, then dequantize so later stages and CKKS get floats.
    levels, scale = None, None
    current = noisy
    if config.num_bits is not None:
        levels, scale = quantize_gradients(noisy, num_bits=config.num_bits)
        current = dequantize_gradients(levels, scale)

    # 5. Sparsify (Top-K on the dequantized values).
    indices = None
    if config.sparsity_ratio is not None:
        current, mask = top_k_sparsify(current, config.sparsity_ratio)
        flat_idx = np.flatnonzero(mask.ravel())
        index_dtype = np.uint32 if array.size <= np.iinfo(np.uint32).max else np.int64
        indices = flat_idx.astype(index_dtype)

    # Compact values in index order.
    source = levels if levels is not None else current
    flat_source = np.asarray(source).ravel()
    values = flat_source if indices is None else flat_source[indices.astype(np.int64)]
    values = values.copy()

    return PipelineResult(
        shape=shape,
        update=np.asarray(current, dtype=np.float64).reshape(shape),
        indices=indices,
        values=values,
        scale=scale,
        num_bits=config.num_bits,
        residual=(noisy - current).reshape(shape),
        noise_std=float(noise_std),
        original_norm=original_norm,
        was_clipped=original_norm > config.max_norm,
    )


def process_client_updates(updates, config, rng=None):
    """
    Process several client updates with one random generator.

    All updates must have the same shape, because encrypted FedAvg
    needs equal-length, position-aligned vectors.

    Returns:
        list[PipelineResult]
    """

    if updates is None or isinstance(updates, (str, bytes)):
        raise TypeError("updates must be a list of numeric arrays.")
    updates = list(updates)
    if not updates:
        raise ValueError("No client updates provided.")

    generator = _make_rng(rng)
    results = [process_update(u, config, generator) for u in updates]

    shapes = {r.shape for r in results}
    if len(shapes) != 1:
        raise ValueError(
            f"All client updates must have the same shape, got {sorted(shapes)}."
        )
    return results


def encrypt_result(context, result):
    """Encrypt a processed update with ``encryption.encrypt_model_weights``."""
    if not isinstance(result, PipelineResult):
        raise TypeError("result must be a PipelineResult.")
    return encrypt_model_weights(context, result.to_ckks_input())


if __name__ == "__main__":
    try:
        from fhe_aggregation import encrypted_fedavg
        from encryption import create_encryption_context, decrypt_model_weights
    except ImportError:
        from .fhe_aggregation import encrypted_fedavg
        from .encryption import create_encryption_context, decrypt_model_weights

    rng = np.random.default_rng(seed=0)
    client_updates = [rng.normal(0.0, 0.05, size=(4, 5)) for _ in range(3)]
    sample_counts = [100, 300, 600]

    config = PipelineConfig(
        max_norm=1.0, epsilon=0.5, delta=1e-5, num_bits=8, sparsity_ratio=0.75
    )
    results = process_client_updates(client_updates, config, rng=42)

    for i, r in enumerate(results, start=1):
        print(
            f"Client {i}: norm {r.original_norm:.4f} "
            f"(clipped={r.was_clipped}), noise std {r.noise_std:.4f}, "
            f"kept {r.num_kept}/{r.num_elements}, "
            f"payload {r.payload_nbytes} B vs dense {r.dense_nbytes} B, "
            f"residual norm {np.linalg.norm(r.residual):.4f}"
        )

    ctx = create_encryption_context()
    encrypted = [encrypt_result(ctx, r) for r in results]
    aggregate = decrypt_model_weights(ctx, encrypted_fedavg(encrypted, sample_counts))
    expected = np.average(
        [r.to_ckks_input() for r in results], axis=0, weights=sample_counts
    )
    print("Aggregate shape restored:", np.reshape(aggregate, results[0].shape).shape)
    print(f"Max |encrypted - plaintext| aggregate error: "
          f"{np.max(np.abs(np.array(aggregate) - expected)):.2e}")
    print("Note: no formal DP guarantee (no privacy accounting).")
