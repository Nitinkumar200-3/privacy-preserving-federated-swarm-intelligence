"""Tests for CKKS encryption and decryption (encryption.py)."""

import numpy as np
import pytest
import tenseal as ts

from encryption import (
    create_encryption_context,
    decrypt_model_weights,
    encrypt_model_weights,
)

# CKKS is approximate; observed error is ~1e-6.
ATOL = 1e-4


def test_context_is_private_ckks(context):
    assert isinstance(context, ts.Context)
    assert context.is_private()
    assert context.global_scale == 2**40


def test_encrypt_returns_ckks_vector(context):
    encrypted = encrypt_model_weights(context, [0.25, 0.5, 0.75, 1.0])
    assert isinstance(encrypted, ts.CKKSVector)
    assert encrypted.size() == 4


@pytest.mark.parametrize(
    "weights",
    [
        [0.25, 0.50, 0.75, 1.00],
        [-3.5, 0.0, 2.25, -0.001],
        [42.0],
        (1, 2, 3),
        np.linspace(-1.0, 1.0, 100),
    ],
)
def test_encrypt_decrypt_roundtrip(context, weights):
    encrypted = encrypt_model_weights(context, weights)
    decrypted = decrypt_model_weights(context, encrypted)
    assert len(decrypted) == len(weights)
    np.testing.assert_allclose(decrypted, np.asarray(weights, float), atol=ATOL)


def test_ciphertext_does_not_contain_plaintext(context):
    weights = [0.25, 0.5, 0.75, 1.0]
    encrypted = encrypt_model_weights(context, weights)
    serialized = encrypted.serialize()
    assert isinstance(serialized, bytes)
    assert np.asarray(weights, dtype=np.float64).tobytes() not in serialized


def test_encryption_is_randomized(context):
    weights = [0.1, 0.2, 0.3]
    a = encrypt_model_weights(context, weights).serialize()
    b = encrypt_model_weights(context, weights).serialize()
    assert a != b


def test_different_key_cannot_recover_weights(context):
    weights = [0.25, 0.5, 0.75, 1.0]
    encrypted = encrypt_model_weights(context, weights)
    other_context = create_encryption_context()
    foreign = ts.ckks_vector_from(other_context, encrypted.serialize())
    decrypted = foreign.decrypt()
    assert not np.allclose(decrypted, weights, atol=1e-2)


def test_decrypt_with_public_context_raises(context, public_context):
    encrypted = encrypt_model_weights(context, [1.0, 2.0])
    server_copy = ts.ckks_vector_from(public_context, encrypted.serialize())
    with pytest.raises(ValueError, match="secret key"):
        decrypt_model_weights(public_context, server_copy)


def test_public_context_can_encrypt(context, public_context):
    encrypted = encrypt_model_weights(public_context, [1.5, -2.5])
    as_private = ts.ckks_vector_from(context, encrypted.serialize())
    np.testing.assert_allclose(
        decrypt_model_weights(context, as_private), [1.5, -2.5], atol=ATOL
    )


# ---- invalid input handling ---------------------------------------------

@pytest.mark.parametrize(
    "weights, error",
    [
        ([], ValueError),
        ([1.0, float("nan")], ValueError),
        ([float("inf")], ValueError),
        (None, TypeError),
        ("0.1,0.2", TypeError),
        (3.14, TypeError),
        ({"a": 1.0}, TypeError),
        ([1.0, "2.0"], TypeError),
        ([True, False], TypeError),
        ([[1.0, 2.0], [3.0, 4.0]], TypeError),
        ([1.0, None], TypeError),
    ],
)
def test_encrypt_rejects_invalid_weights(context, weights, error):
    with pytest.raises(error):
        encrypt_model_weights(context, weights)


@pytest.mark.parametrize("bad_context", [None, "context", object()])
def test_encrypt_rejects_invalid_context(bad_context):
    with pytest.raises(TypeError):
        encrypt_model_weights(bad_context, [1.0, 2.0])


@pytest.mark.parametrize("not_a_vector", [None, [1.0, 2.0], b"bytes"])
def test_decrypt_rejects_non_ckks_vector(context, not_a_vector):
    with pytest.raises(TypeError):
        decrypt_model_weights(context, not_a_vector)
