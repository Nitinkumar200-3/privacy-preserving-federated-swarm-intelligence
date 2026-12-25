
"""
Module 2: Communication Optimization

Gradient compression for federated model updates:

* Symmetric uniform quantization with a configurable bit width.
* Top-K (magnitude-based) sparsification with a configurable
  sparsity ratio.

Both work on numpy arrays of any shape and are lossy: they reduce
the size of an update at the cost of a bounded approximation error.
"""

import math
import numbers

import numpy as np

MIN_BITS = 2
MAX_BITS = 32


def _validate_gradients(gradients):
    """
    Convert ``gradients`` to a float64 array after validation.

    Raises:
        TypeError: if the input is not numeric (strings, booleans,
            objects, ragged nested lists, None).
        ValueError: if it is empty or contains NaN or infinity.
    """

    if gradients is None:
        raise TypeError("Gradients must be a numeric array, got None.")

    try:
        array = np.asarray(gradients)
    except ValueError:
        # Ragged nested sequences raise ValueError in numpy >= 1.24.
        raise TypeError(
            "Gradients must be a regular (non-ragged) numeric array."
        ) from None

    if array.dtype.kind not in "iuf":
        raise TypeError(
            "Gradients must contain only integer or floating-point "
            f"values (got dtype {array.dtype})."
        )

    if array.size == 0:
        raise ValueError("Gradients cannot be empty.")

    array = array.astype(np.float64)

    if not np.all(np.isfinite(array)):
        raise ValueError("Gradients must contain finite values.")

    return array


def _validate_num_bits(num_bits):
    if isinstance(num_bits, bool) or not isinstance(num_bits, numbers.Integral):
        raise TypeError(
            f"num_bits must be an integer, got {type(num_bits).__name__}."
        )
    if not MIN_BITS <= num_bits <= MAX_BITS:
        raise ValueError(
            f"num_bits must be between {MIN_BITS} and {MAX_BITS}, "
            f"got {num_bits}."
        )
    return int(num_bits)


def _integer_dtype(num_bits):
    """Smallest signed integer type that holds the quantized levels."""
    if num_bits <= 8:
        return np.int8
    if num_bits <= 16:
        return np.int16
    return np.int32


# ---- quantization --------------------------------------------------------

def quantize_gradients(gradients, num_bits=8):
    """
    Symmetric uniform quantization.

    Each value x is mapped to an integer level

        q = clip(round(x / scale), -q_max, q_max)
        q_max = 2**(num_bits - 1) - 1
        scale = max(|x|) / q_max

    so the grid is symmetric around zero: zero maps exactly to 0 and
    negative values keep their sign. The reconstruction error per
    element is at most ``scale / 2``.

    Args:
        gradients: numeric array of any shape.
        num_bits: bit width, from 2 to 32 (default 8).

    Returns:
        tuple(numpy.ndarray, float): the integer levels (same shape as
        the input, smallest signed integer dtype that fits) and the
        scale needed by ``dequantize_gradients``. For an all-zero input
        the levels are all 0 and the scale is 1.0.

    Raises:
        TypeError: non-numeric gradients or non-integer ``num_bits``.
        ValueError: empty or non-finite gradients, ``num_bits`` out of range.
    """

    array = _validate_gradients(gradients)
    num_bits = _validate_num_bits(num_bits)

    q_max = 2 ** (num_bits - 1) - 1
    max_abs = float(np.max(np.abs(array)))

    if max_abs == 0.0:
        return np.zeros(array.shape, dtype=_integer_dtype(num_bits)), 1.0

    scale = max_abs / q_max
    levels = np.clip(np.rint(array / scale), -q_max, q_max)

    return levels.astype(_integer_dtype(num_bits)), scale


def dequantize_gradients(quantized, scale):
    """
    Reconstruct approximate gradients from quantized levels.

    Args:
        quantized: integer array from ``quantize_gradients``.
        scale: positive, finite scale from ``quantize_gradients``.

    Returns:
        numpy.ndarray: float64 array with the same shape as ``quantized``.

    Raises:
        TypeError: if ``quantized`` is not an integer array or
            ``scale`` is not a number.
        ValueError: if ``quantized`` is empty or ``scale`` is not
            positive and finite.
    """

    if quantized is None:
        raise TypeError("quantized must be an integer array, got None.")

    levels = np.asarray(quantized)

    # Check emptiness first: np.asarray([]) has a float dtype.
    if levels.size == 0:
        raise ValueError("quantized cannot be empty.")

    if levels.dtype.kind not in "iu":
        raise TypeError(
            f"quantized must be an integer array (got dtype {levels.dtype})."
        )

    if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
        raise TypeError(f"scale must be a number, got {type(scale).__name__}.")

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite.")

    return levels.astype(np.float64) * float(scale)


# ---- sparsification ------------------------------------------------------

def _validate_sparsity(sparsity_ratio):
    if isinstance(sparsity_ratio, bool) or not isinstance(
        sparsity_ratio, numbers.Real
    ):
        raise TypeError(
            "sparsity_ratio must be a number, "
            f"got {type(sparsity_ratio).__name__}."
        )
    if not math.isfinite(sparsity_ratio) or not 0.0 <= sparsity_ratio < 1.0:
        raise ValueError(
            "sparsity_ratio must be in [0, 1) "
            f"(fraction of entries set to zero), got {sparsity_ratio}."
        )
    return float(sparsity_ratio)


def top_k_sparsify(gradients, sparsity_ratio=0.9):
    """
    Top-K magnitude sparsification.

    Keeps the k entries with the largest absolute value and sets all
    others to zero, where

        k = max(1, ceil(n * (1 - sparsity_ratio)))

    and n is the number of elements. Ties in magnitude are broken by
    position (earlier elements win), so the result is deterministic.

    Args:
        gradients: numeric array of any shape.
        sparsity_ratio: fraction of entries to drop, in [0, 1)
            (default 0.9, i.e. keep the top 10%). 0 keeps everything.

    Returns:
        tuple(numpy.ndarray, numpy.ndarray): the sparsified float64
        array and a boolean mask of the kept positions, both with the
        same shape as the input. ``gradients - sparse`` is the dropped
        residual (useful for error feedback).

    Raises:
        TypeError: non-numeric gradients or ``sparsity_ratio``.
        ValueError: empty or non-finite gradients, or
            ``sparsity_ratio`` outside [0, 1).
    """

    array = _validate_gradients(gradients)
    sparsity_ratio = _validate_sparsity(sparsity_ratio)

    flat = array.ravel()
    # Round first so float noise (e.g. 1000 * (1 - 0.99) = 10.000...09)
    # does not push ceil() up by one.
    k = max(1, math.ceil(round(flat.size * (1.0 - sparsity_ratio), 9)))
    k = min(k, flat.size)

    order = np.argsort(-np.abs(flat), kind="stable")
    mask_flat = np.zeros(flat.size, dtype=bool)
    mask_flat[order[:k]] = True

    sparse = np.where(mask_flat, flat, 0.0).reshape(array.shape)
    return sparse, mask_flat.reshape(array.shape)


if __name__ == "__main__":
    # Demonstration with a synthetic gradient.
    rng = np.random.default_rng(seed=0)
    gradients = rng.normal(0.0, 0.1, size=(4, 5))
    gradients[0, 0] = 0.0

    print("Original gradients (shape", gradients.shape, "):")
    print(np.round(gradients, 4))

    for bits in (8, 4, 2):
        levels, scale = quantize_gradients(gradients, num_bits=bits)
        restored = dequantize_gradients(levels, scale)
        error = float(np.max(np.abs(restored - gradients)))
        print(
            f"\n{bits}-bit quantization: dtype={levels.dtype}, "
            f"scale={scale:.6f}, max error={error:.6f} "
            f"(bound scale/2={scale / 2:.6f})"
        )

    levels, scale = quantize_gradients(gradients, num_bits=8)
    print("\n8-bit levels:")
    print(levels)

    sparse, mask = top_k_sparsify(gradients, sparsity_ratio=0.75)
    print(
        f"\nTop-K sparsification (sparsity 0.75): kept "
        f"{int(mask.sum())} of {mask.size} values, shape {sparse.shape}"
    )
    print(np.round(sparse, 4))
