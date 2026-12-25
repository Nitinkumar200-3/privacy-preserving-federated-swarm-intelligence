"""Integration tests for the client-side privacy pipeline (privacy_pipeline.py)."""

import warnings

import numpy as np
import pytest
import tenseal as ts

from differential_privacy import calculate_noise_scale
from encryption import decrypt_model_weights
from fhe_aggregation import encrypted_fedavg
from optimization import quantize_gradients
from privacy_pipeline import (
    PipelineConfig,
    PipelineResult,
    encrypt_result,
    process_client_updates,
    process_update,
    sparse_payload_to_dense,
)

ATOL = 1e-4


def full_config(**overrides):
    params = dict(max_norm=1.0, epsilon=0.5, delta=1e-5,
                  num_bits=8, sparsity_ratio=0.75)
    params.update(overrides)
    return PipelineConfig(**params)


def no_noise_config(**overrides):
    params = dict(max_norm=1.0, add_noise=False, num_bits=8, sparsity_ratio=0.75)
    params.update(overrides)
    return PipelineConfig(**params)


@pytest.fixture
def update():
    return np.random.default_rng(0).normal(0, 0.1, size=(6, 5))


# ---- complete pipeline execution -----------------------------------------

def test_full_pipeline_runs(update):
    result = process_update(update, full_config(), rng=1)
    assert isinstance(result, PipelineResult)
    assert result.num_elements == 30
    assert result.num_kept == 8  # ceil(30 * 0.25)
    assert result.noise_std == pytest.approx(calculate_noise_scale(1.0, 0.5, 1e-5))
    assert result.scale is not None and result.num_bits == 8


def test_stages_compose_exactly_without_noise():
    """Clip -> quantize -> Top-K, checked by hand on a small vector."""
    update = np.array([3.0, -4.0, 0.0, 0.0])  # norm 5 -> clipped to norm 1
    result = process_update(update, no_noise_config(num_bits=8, sparsity_ratio=0.5))
    assert result.was_clipped
    assert result.original_norm == pytest.approx(5.0)
    # clipped = [0.6, -0.8, 0, 0]; scale = 0.8/127
    scale = 0.8 / 127
    assert result.scale == pytest.approx(scale)
    np.testing.assert_allclose(result.update, [95 * scale, -0.8, 0.0, 0.0])
    np.testing.assert_array_equal(result.indices, [0, 1])
    np.testing.assert_array_equal(result.values, [95, -127])  # 0.6/scale = 95.25


def test_stages_can_be_disabled():
    update = np.array([0.1, -0.2, 0.3])
    result = process_update(
        update, PipelineConfig(add_noise=False, num_bits=None, sparsity_ratio=None)
    )
    np.testing.assert_array_equal(result.update, update)  # norm < max_norm
    assert result.indices is None and result.scale is None
    assert result.noise_std == 0.0
    assert not np.any(result.residual)


def test_clipping_bounds_norm_before_noise():
    big = np.full(100, 10.0)
    result = process_update(big, no_noise_config(num_bits=None, sparsity_ratio=None))
    assert result.was_clipped
    assert np.linalg.norm(result.update) == pytest.approx(1.0)


def test_kept_values_match_quantized_levels(update):
    result = process_update(update, full_config(), rng=3)
    flat = result.update.ravel()
    idx = result.indices.astype(np.int64)
    np.testing.assert_allclose(flat[idx], result.values * result.scale)
    dropped = np.setdiff1d(np.arange(flat.size), idx)
    assert np.all(flat[dropped] == 0.0)
    assert np.all(np.abs(result.values) <= 127)


def test_residual_accounts_for_everything_not_sent(update):
    """noisy update == sent update + residual: nothing is lost silently."""
    config = full_config()
    result = process_update(update, config, rng=7)
    reference = process_update(update, PipelineConfig(
        max_norm=1.0, epsilon=0.5, delta=1e-5, num_bits=None, sparsity_ratio=None
    ), rng=7)
    np.testing.assert_allclose(result.update + result.residual, reference.update)


# ---- output shape and finite values --------------------------------------

@pytest.mark.parametrize("shape", [(1,), (10,), (4, 5), (2, 3, 4), (1, 1, 8, 8)])
def test_output_shape_preserved(shape):
    update = np.random.default_rng(1).normal(size=shape)
    result = process_update(update, full_config(), rng=0)
    assert result.shape == shape
    assert result.update.shape == shape
    assert result.residual.shape == shape
    assert len(result.to_ckks_input()) == int(np.prod(shape))


@pytest.mark.parametrize("config_factory", [full_config, no_noise_config])
def test_outputs_are_finite(update, config_factory):
    result = process_update(update, config_factory(), rng=5)
    assert np.all(np.isfinite(result.update))
    assert np.all(np.isfinite(result.residual))
    assert all(np.isfinite(result.to_ckks_input()))


def test_ckks_input_is_flat_python_floats(update):
    values = process_update(update, full_config(), rng=0).to_ckks_input()
    assert isinstance(values, list)
    assert all(type(v) is float for v in values)


def test_zero_update():
    result = process_update(np.zeros((3, 3)), no_noise_config())
    assert np.all(result.update == 0.0)
    assert result.scale == 1.0
    assert not result.was_clipped


# ---- sparse representation -----------------------------------------------

@pytest.mark.parametrize("config", [
    dict(num_bits=8, sparsity_ratio=0.9),
    dict(num_bits=None, sparsity_ratio=0.9),
    dict(num_bits=4, sparsity_ratio=None),
    dict(num_bits=None, sparsity_ratio=None),
])
def test_sparse_payload_roundtrip(update, config):
    result = process_update(update, full_config(**config), rng=2)
    payload = result.to_sparse_payload()
    np.testing.assert_array_equal(sparse_payload_to_dense(payload), result.update)


def test_payload_is_smaller_than_dense():
    update = np.random.default_rng(0).normal(size=1000)
    result = process_update(update, full_config(num_bits=8, sparsity_ratio=0.9), rng=0)
    # 100 x uint32 index + 100 x int8 level + 8-byte scale
    assert result.payload_nbytes == 100 * 4 + 100 * 1 + 8
    assert result.dense_nbytes == 8000
    assert result.indices.dtype == np.uint32
    assert result.values.dtype == np.int8


def test_payload_is_a_copy(update):
    result = process_update(update, full_config(), rng=0)
    payload = result.to_sparse_payload()
    payload["values"][:] = 0
    assert np.any(result.values != 0)


def test_inconsistent_payload_raises(update):
    payload = process_update(update, full_config(), rng=0).to_sparse_payload()
    bad = dict(payload, indices=payload["indices"][:-1])
    with pytest.raises(ValueError):
        sparse_payload_to_dense(bad)
    bad = dict(payload, indices=np.full_like(payload["indices"], 10_000))
    with pytest.raises(ValueError):
        sparse_payload_to_dense(bad)


# ---- reproducible noise --------------------------------------------------

def test_same_seed_gives_identical_output(update):
    a = process_update(update, full_config(), rng=123)
    b = process_update(update, full_config(), rng=123)
    np.testing.assert_array_equal(a.update, b.update)
    np.testing.assert_array_equal(a.residual, b.residual)


def test_same_generator_state_gives_identical_output(update):
    a = process_update(update, full_config(), rng=np.random.default_rng(9))
    b = process_update(update, full_config(), rng=np.random.default_rng(9))
    np.testing.assert_array_equal(a.update, b.update)


def test_different_seeds_give_different_noise(update):
    a = process_update(update, full_config(sparsity_ratio=None), rng=1)
    b = process_update(update, full_config(sparsity_ratio=None), rng=2)
    assert not np.array_equal(a.update, b.update)


def test_multi_client_processing_is_reproducible(update):
    updates = [update, update * 2, update * -1]
    a = process_client_updates(updates, full_config(), rng=11)
    b = process_client_updates(updates, full_config(), rng=11)
    for ra, rb in zip(a, b):
        np.testing.assert_array_equal(ra.update, rb.update)

def test_clients_get_independent_noise(update):
    same = process_client_updates([update, update], full_config(sparsity_ratio=None), rng=11)
    assert not np.array_equal(same[0].update, same[1].update)


def test_noise_has_expected_scale():
    update = np.zeros(20_000)
    config = full_config(num_bits=None, sparsity_ratio=None)
    result = process_update(update, config, rng=0)
    assert np.std(result.update) == pytest.approx(result.noise_std, rel=0.03)
    assert abs(np.mean(result.update)) < 0.05 * result.noise_std


# ---- compatibility with existing encryption functions --------------------

def test_encrypt_and_decrypt_processed_update(context, update):
    result = process_update(update, full_config(), rng=0)
    encrypted = encrypt_result(context, result)
    assert isinstance(encrypted, ts.CKKSVector)
    decrypted = np.reshape(decrypt_model_weights(context, encrypted), result.shape)
    np.testing.assert_allclose(decrypted, result.update, atol=ATOL)


def test_encrypted_fedavg_of_pipeline_outputs(context, public_context):
    rng = np.random.default_rng(4)
    updates = [rng.normal(0, 0.1, size=(8, 4)) for _ in range(4)]
    counts = [50, 150, 300, 500]
    results = process_client_updates(updates, full_config(), rng=21)

    payloads = [encrypt_result(context, r).serialize() for r in results]
    server = [ts.ckks_vector_from(public_context, p) for p in payloads]
    aggregate = ts.ckks_vector_from(
        context, encrypted_fedavg(server, counts).serialize()
    )

    expected = np.average([r.update for r in results], axis=0, weights=counts)
    np.testing.assert_allclose(
        np.reshape(decrypt_model_weights(context, aggregate), (8, 4)),
        expected, atol=ATOL,
    )


def test_quantized_levels_must_be_dequantized_for_aggregation():
    """Raw levels from different clients use different scales, so they
    cannot be averaged directly; dequantized values can."""
    a = np.array([1.0, 0.25])
    b = np.array([0.1, 0.025])
    la, sa = quantize_gradients(a, 8)
    lb, sb = quantize_gradients(b, 8)
    np.testing.assert_array_equal(la, lb)       # identical levels...
    assert sa != sb                            # ...different scales
    ra = process_update(a, no_noise_config(sparsity_ratio=None, max_norm=10.0))
    rb = process_update(b, no_noise_config(sparsity_ratio=None, max_norm=10.0))
    np.testing.assert_allclose((ra.update + rb.update) / 2, (a + b) / 2, atol=1e-2)


# ---- different input sizes -----------------------------------------------

@pytest.mark.parametrize("size", [1, 2, 17, 100, 4096, 5000, 20_000])
def test_different_input_sizes(context, size):
    update = np.random.default_rng(size).normal(0, 0.01, size=size)
    result = process_update(update, full_config(sparsity_ratio=0.9), rng=size)
    assert result.num_kept == max(1, int(np.ceil(size * 0.1 - 1e-9)))
    if size <= 5000:  # keep the test fast; encryption covered for > 1 ciphertext
        decrypted = decrypt_model_weights(context, encrypt_result(context, result))
        np.testing.assert_allclose(decrypted, result.update.ravel(), atol=ATOL)


# ---- invalid input handling ----------------------------------------------

@pytest.mark.parametrize("bad_update, error", [
    ([], ValueError),
    ([1.0, float("nan")], ValueError),
    ([float("inf")], ValueError),
    (None, TypeError),
    ("abc", TypeError),
    ([True, False], TypeError),
    ([[1.0, 2.0], [3.0]], TypeError),
])
def test_invalid_update_rejected(bad_update, error):
    with pytest.raises(error):
        process_update(bad_update, full_config(), rng=0)


@pytest.mark.parametrize("kwargs, error", [
    (dict(max_norm=0), ValueError),
    (dict(max_norm=-1.0), ValueError),
    (dict(max_norm=float("nan")), ValueError),
    (dict(max_norm="1"), ValueError),
    (dict(epsilon=0.5, delta=None), ValueError),
    (dict(epsilon=None, delta=1e-5), ValueError),
    (dict(epsilon=0.0, delta=1e-5), ValueError),
    (dict(epsilon=0.5, delta=1.0), ValueError),
    (dict(epsilon=0.5, delta=1e-5, num_bits=1), ValueError),
    (dict(epsilon=0.5, delta=1e-5, num_bits=8.0), TypeError),
    (dict(epsilon=0.5, delta=1e-5, sparsity_ratio=1.0), ValueError),
    (dict(epsilon=0.5, delta=1e-5, sparsity_ratio="0.5"), TypeError),
    (dict(add_noise="yes", epsilon=0.5, delta=1e-5), TypeError),
])
def test_invalid_config_rejected(kwargs, error):
    with pytest.raises(error):
        PipelineConfig(**kwargs)


def test_epsilon_at_least_one_warns():
    with pytest.warns(UserWarning, match="epsilon < 1"):
        PipelineConfig(epsilon=1.0, delta=1e-5)


def test_epsilon_below_one_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PipelineConfig(epsilon=0.5, delta=1e-5)


def test_noise_free_config_needs_no_privacy_params():
    assert PipelineConfig(add_noise=False).epsilon is None


@pytest.mark.parametrize("bad_config", [None, {"max_norm": 1.0}, "config"])
def test_invalid_config_type_rejected(update, bad_config):
    with pytest.raises(TypeError):
        process_update(update, bad_config)


@pytest.mark.parametrize("bad_rng", ["seed", 1.5, True, object()])
def test_invalid_rng_rejected(update, bad_rng):
    with pytest.raises(TypeError):
        process_update(update, full_config(), rng=bad_rng)


def test_client_updates_must_share_shape():
    with pytest.raises(ValueError, match="same shape"):
        process_client_updates([np.zeros(4), np.zeros(5)], no_noise_config())


@pytest.mark.parametrize("bad, error", [([], ValueError), (None, TypeError),
                                        ("abc", TypeError)])
def test_invalid_client_list_rejected(bad, error):
    with pytest.raises(error):
        process_client_updates(bad, no_noise_config())


def test_encrypt_result_rejects_non_result(context):
    with pytest.raises(TypeError):
        encrypt_result(context, [0.1, 0.2])
