"""Tests for gradient quantization and sparsification (optimization.py)."""

import numpy as np
import pytest

from optimization import (
    dequantize_gradients,
    quantize_gradients,
    top_k_sparsify,
)


# ---- quantization correctness --------------------------------------------

def test_quantization_known_values():
    # 8 bits -> q_max = 127, scale = 1.0 / 127
    levels, scale = quantize_gradients([1.0, -1.0, 0.5, 0.0], num_bits=8)
    assert scale == pytest.approx(1.0 / 127)
    np.testing.assert_array_equal(levels, [127, -127, 64, 0])


def test_max_magnitude_maps_to_extreme_level():
    levels, _ = quantize_gradients([0.2, -0.8, 0.4], num_bits=4)  # q_max = 7
    np.testing.assert_array_equal(levels, [2, -7, 4])


def test_dequantize_roundtrip_within_error_bound():
    rng = np.random.default_rng(1)
    grads = rng.normal(0, 1, size=1000)
    levels, scale = quantize_gradients(grads, num_bits=8)
    restored = dequantize_gradients(levels, scale)
    assert np.max(np.abs(restored - grads)) <= scale / 2 + 1e-12


@pytest.mark.parametrize("num_bits", [2, 3, 4, 8, 12, 16, 24, 32])
def test_different_bit_widths(num_bits):
    rng = np.random.default_rng(num_bits)
    grads = rng.uniform(-5, 5, size=500)
    levels, scale = quantize_gradients(grads, num_bits=num_bits)
    q_max = 2 ** (num_bits - 1) - 1

    assert np.issubdtype(levels.dtype, np.signedinteger)
    assert levels.dtype.itemsize * 8 >= num_bits
    assert np.max(np.abs(levels)) <= q_max
    assert np.max(np.abs(levels)) == q_max  # max |x| hits the top level
    restored = dequantize_gradients(levels, scale)
    assert np.max(np.abs(restored - grads)) <= scale / 2 + 1e-9


@pytest.mark.parametrize("num_bits, dtype", [(2, np.int8), (8, np.int8),
                                             (9, np.int16), (16, np.int16),
                                             (17, np.int32), (32, np.int32)])
def test_smallest_integer_dtype_is_used(num_bits, dtype):
    levels, _ = quantize_gradients([0.5, -1.0], num_bits=num_bits)
    assert levels.dtype == dtype


def test_more_bits_give_smaller_error():
    rng = np.random.default_rng(7)
    grads = rng.normal(0, 1, size=2000)
    errors = []
    for bits in (2, 4, 8, 16):
        levels, scale = quantize_gradients(grads, num_bits=bits)
        errors.append(np.mean(np.abs(dequantize_gradients(levels, scale) - grads)))
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 1e-3


def test_two_bit_quantization_is_ternary():
    levels, _ = quantize_gradients([-0.9, -0.1, 0.0, 0.2, 1.0], num_bits=2)
    assert set(np.unique(levels)) <= {-1, 0, 1}
    np.testing.assert_array_equal(levels, [-1, 0, 0, 0, 1])


def test_quantization_preserves_shape():
    grads = np.arange(24, dtype=float).reshape(2, 3, 4) - 12
    levels, scale = quantize_gradients(grads, num_bits=8)
    assert levels.shape == grads.shape
    assert dequantize_gradients(levels, scale).shape == grads.shape


def test_quantization_accepts_lists_and_integers():
    levels, scale = quantize_gradients([1, 2, -4], num_bits=8)
    np.testing.assert_allclose(
        dequantize_gradients(levels, scale), [1, 2, -4], atol=scale / 2
    )


def test_quantization_does_not_modify_input():
    grads = np.array([0.3, -0.6, 0.9])
    original = grads.copy()
    quantize_gradients(grads, num_bits=4)
    np.testing.assert_array_equal(grads, original)


# ---- negative and zero values --------------------------------------------

def test_all_zero_gradients():
    levels, scale = quantize_gradients(np.zeros((3, 3)), num_bits=8)
    assert scale == 1.0
    assert levels.shape == (3, 3)
    assert np.all(levels == 0)
    np.testing.assert_array_equal(dequantize_gradients(levels, scale), 0.0)


def test_zero_maps_exactly_to_zero():
    levels, scale = quantize_gradients([0.0, 0.37, -0.81, 0.0], num_bits=4)
    assert levels[0] == 0 and levels[3] == 0
    restored = dequantize_gradients(levels, scale)
    assert restored[0] == 0.0 and restored[3] == 0.0


def test_negative_gradients_keep_sign():
    grads = np.array([-0.5, -0.25, -1.0, -0.75])
    levels, scale = quantize_gradients(grads, num_bits=8)
    assert np.all(levels < 0)
    assert np.all(dequantize_gradients(levels, scale) < 0)


def test_quantization_is_symmetric():
    grads = np.array([0.1, 0.33, 0.7, 1.0])
    pos, s1 = quantize_gradients(grads, num_bits=6)
    neg, s2 = quantize_gradients(-grads, num_bits=6)
    assert s1 == s2
    np.testing.assert_array_equal(neg, -pos)


def test_single_negative_value():
    levels, scale = quantize_gradients([-3.0], num_bits=8)
    assert levels[0] == -127
    np.testing.assert_allclose(dequantize_gradients(levels, scale), [-3.0])


# ---- sparsification correctness ------------------------------------------

def test_top_k_known_values():
    grads = np.array([0.1, -0.9, 0.3, 0.05, -0.4, 0.2])
    sparse, mask = top_k_sparsify(grads, sparsity_ratio=0.5)  # keep 3
    np.testing.assert_array_equal(sparse, [0.0, -0.9, 0.3, 0.0, -0.4, 0.0])
    np.testing.assert_array_equal(mask, [False, True, True, False, True, False])


def test_kept_values_are_unchanged_and_largest():
    rng = np.random.default_rng(3)
    grads = rng.normal(0, 1, size=200)
    sparse, mask = top_k_sparsify(grads, sparsity_ratio=0.9)
    assert mask.sum() == 20
    np.testing.assert_array_equal(sparse[mask], grads[mask])
    assert np.all(sparse[~mask] == 0.0)
    assert np.min(np.abs(grads[mask])) >= np.max(np.abs(grads[~mask]))


@pytest.mark.parametrize("ratio, n, expected_k", [
    (0.0, 10, 10), (0.5, 10, 5), (0.9, 10, 1), (0.95, 10, 1),
    (0.99, 1000, 10), (0.75, 7, 2), (0.999, 5, 1),
])
def test_number_of_kept_entries(ratio, n, expected_k):
    grads = np.arange(1, n + 1, dtype=float)
    _, mask = top_k_sparsify(grads, sparsity_ratio=ratio)
    assert mask.sum() == expected_k


def test_zero_sparsity_keeps_everything():
    grads = np.array([[0.1, -0.2], [0.0, 0.4]])
    sparse, mask = top_k_sparsify(grads, sparsity_ratio=0.0)
    np.testing.assert_array_equal(sparse, grads)
    assert mask.all()


def test_negative_values_selected_by_magnitude():
    sparse, _ = top_k_sparsify([0.1, -5.0, 0.2, 3.0], sparsity_ratio=0.5)
    np.testing.assert_array_equal(sparse, [0.0, -5.0, 0.0, 3.0])


def test_ties_broken_by_position():
    sparse, mask = top_k_sparsify([1.0, -1.0, 1.0, 1.0], sparsity_ratio=0.5)
    np.testing.assert_array_equal(mask, [True, True, False, False])
    np.testing.assert_array_equal(sparse, [1.0, -1.0, 0.0, 0.0])


def test_all_zero_input_sparsifies_to_zero():
    sparse, mask = top_k_sparsify(np.zeros((4, 4)), sparsity_ratio=0.5)
    assert sparse.shape == (4, 4)
    assert np.all(sparse == 0.0)
    assert mask.sum() == 8


def test_residual_reconstructs_original():
    rng = np.random.default_rng(5)
    grads = rng.normal(size=(5, 6))
    sparse, _ = top_k_sparsify(grads, sparsity_ratio=0.8)
    np.testing.assert_allclose(sparse + (grads - sparse), grads)


def test_sparsify_does_not_modify_input():
    grads = np.array([0.5, -0.1, 0.3])
    original = grads.copy()
    top_k_sparsify(grads, sparsity_ratio=0.5)
    np.testing.assert_array_equal(grads, original)


# ---- shape preservation --------------------------------------------------

@pytest.mark.parametrize("shape", [(7,), (3, 4), (2, 3, 4), (1, 1, 5, 2), (1,)])
def test_sparsify_preserves_shape(shape):
    rng = np.random.default_rng(0)
    grads = rng.normal(size=shape)
    sparse, mask = top_k_sparsify(grads, sparsity_ratio=0.5)
    assert sparse.shape == shape
    assert mask.shape == shape
    assert mask.dtype == bool


def test_top_k_is_global_across_dimensions():
    grads = np.array([[0.1, 0.2], [5.0, 4.0]])
    sparse, _ = top_k_sparsify(grads, sparsity_ratio=0.5)
    np.testing.assert_array_equal(sparse, [[0.0, 0.0], [5.0, 4.0]])


def test_sparsify_then_quantize_pipeline():
    rng = np.random.default_rng(11)
    grads = rng.normal(size=(8, 8))
    sparse, mask = top_k_sparsify(grads, sparsity_ratio=0.75)
    levels, scale = quantize_gradients(sparse, num_bits=8)
    restored = dequantize_gradients(levels, scale)
    assert restored.shape == grads.shape
    assert np.all(restored[~mask] == 0.0)
    assert np.max(np.abs(restored - sparse)) <= scale / 2 + 1e-12


# ---- invalid input handling ----------------------------------------------

BAD_GRADIENTS = [
    ([], ValueError),
    (np.array([]), ValueError),
    ([1.0, float("nan")], ValueError),
    ([float("inf"), 1.0], ValueError),
    ([-float("inf")], ValueError),
    (None, TypeError),
    ("0.1, 0.2", TypeError),
    (["a", "b"], TypeError),
    ([1.0, "2.0"], TypeError),
    ([True, False], TypeError),
    ([1.0, None], TypeError),
    ([[1.0, 2.0], [3.0]], TypeError),
    ([1 + 2j, 3j], TypeError),
    ({"a": 1.0}, TypeError),
]


@pytest.mark.parametrize("grads, error", BAD_GRADIENTS)
def test_quantize_rejects_invalid_gradients(grads, error):
    with pytest.raises(error):
        quantize_gradients(grads, num_bits=8)


@pytest.mark.parametrize("grads, error", BAD_GRADIENTS)
def test_sparsify_rejects_invalid_gradients(grads, error):
    with pytest.raises(error):
        top_k_sparsify(grads, sparsity_ratio=0.5)


@pytest.mark.parametrize("bits, error", [
    (0, ValueError), (1, ValueError), (33, ValueError), (64, ValueError),
    (-8, ValueError), (8.0, TypeError), (4.5, TypeError), ("8", TypeError),
    (None, TypeError), (True, TypeError),
])
def test_quantize_rejects_invalid_bit_width(bits, error):
    with pytest.raises(error):
        quantize_gradients([0.1, 0.2], num_bits=bits)


def test_numpy_integer_bit_width_accepted():
    levels, _ = quantize_gradients([0.1, -0.2], num_bits=np.int64(4))
    assert np.max(np.abs(levels)) == 7


@pytest.mark.parametrize("ratio, error", [
    (1.0, ValueError), (1.5, ValueError), (-0.1, ValueError),
    (float("nan"), ValueError), (float("inf"), ValueError),
    ("0.5", TypeError), (None, TypeError), (True, TypeError),
])
def test_sparsify_rejects_invalid_ratio(ratio, error):
    with pytest.raises(error):
        top_k_sparsify([0.1, 0.2, 0.3], sparsity_ratio=ratio)


@pytest.mark.parametrize("levels, scale, error", [
    ([1.5, 2.0], 0.1, TypeError),
    ([True, False], 0.1, TypeError),
    (None, 0.1, TypeError),
    ([], 0.1, ValueError),
    ([1, 2], 0.0, ValueError),
    ([1, 2], -0.1, ValueError),
    ([1, 2], float("nan"), ValueError),
    ([1, 2], float("inf"), ValueError),
    ([1, 2], "0.1", TypeError),
    ([1, 2], None, TypeError),
])
def test_dequantize_rejects_invalid_input(levels, scale, error):
    with pytest.raises(error):
        dequantize_gradients(levels, scale)
