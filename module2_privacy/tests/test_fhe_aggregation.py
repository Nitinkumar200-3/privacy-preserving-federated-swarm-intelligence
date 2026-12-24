"""Tests for encrypted weighted Federated Averaging (fhe_aggregation.py)."""

import numpy as np
import pytest
import tenseal as ts

from encryption import decrypt_model_weights, encrypt_model_weights
from fhe_aggregation import encrypted_fedavg

ATOL = 1e-4


def _encrypt_all(context, client_weights):
    return [encrypt_model_weights(context, w) for w in client_weights]


def _plain_fedavg(client_weights, counts):
    """Independent plaintext reference."""
    return np.average(np.asarray(client_weights, float), axis=0, weights=counts)


# ---- encrypted aggregation with multiple simulated clients --------------

@pytest.mark.parametrize("num_clients", [1, 2, 5, 10])
def test_aggregation_multiple_clients(context, num_clients):
    rng = np.random.default_rng(seed=num_clients)
    client_weights = rng.normal(0.0, 1.0, size=(num_clients, 16))
    counts = rng.integers(10, 1000, size=num_clients).tolist()

    result = encrypted_fedavg(_encrypt_all(context, client_weights), counts)

    assert isinstance(result, ts.CKKSVector)
    np.testing.assert_allclose(
        decrypt_model_weights(context, result),
        _plain_fedavg(client_weights, counts),
        atol=ATOL,
    )


def test_single_client_returns_its_own_update(context):
    weights = [0.3, -0.7, 1.1]
    result = encrypted_fedavg(_encrypt_all(context, [weights]), [42])
    np.testing.assert_allclose(
        decrypt_model_weights(context, result), weights, atol=ATOL
    )


def test_aggregation_on_server_with_public_context(context, public_context):
    """The server aggregates without ever holding the secret key."""
    client_weights = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    counts = [100, 300, 600]

    payloads = [u.serialize() for u in _encrypt_all(context, client_weights)]
    server_updates = [ts.ckks_vector_from(public_context, p) for p in payloads]
    assert not public_context.is_private()

    encrypted_avg = encrypted_fedavg(server_updates, counts)
    received = ts.ckks_vector_from(context, encrypted_avg.serialize())

    np.testing.assert_allclose(
        decrypt_model_weights(context, received),
        _plain_fedavg(client_weights, counts),
        atol=ATOL,
    )


def test_aggregation_does_not_modify_client_updates(context):
    client_weights = [[1.0, 2.0], [3.0, 4.0]]
    updates = _encrypt_all(context, client_weights)
    encrypted_fedavg(updates, [1, 3])
    for update, original in zip(updates, client_weights):
        np.testing.assert_allclose(
            decrypt_model_weights(context, update), original, atol=ATOL
        )


def test_aggregation_larger_than_one_ciphertext(context):
    """Vectors longer than 4096 slots span several ciphertexts."""
    rng = np.random.default_rng(0)
    client_weights = rng.uniform(-1, 1, size=(3, 5000))
    counts = [10, 20, 30]
    result = encrypted_fedavg(_encrypt_all(context, client_weights), counts)
    np.testing.assert_allclose(
        decrypt_model_weights(context, result),
        _plain_fedavg(client_weights, counts),
        atol=ATOL,
    )


# ---- weighted averaging correctness -------------------------------------

def test_weighted_average_known_values(context):
    # (1*[0,0] + 3*[4,8]) / 4 = [3, 6]
    result = encrypted_fedavg(
        _encrypt_all(context, [[0.0, 0.0], [4.0, 8.0]]), [1, 3]
    )
    np.testing.assert_allclose(
        decrypt_model_weights(context, result), [3.0, 6.0], atol=ATOL
    )


def test_equal_counts_give_simple_mean(context):
    client_weights = [[1.0, -1.0], [2.0, -2.0], [6.0, -6.0]]
    result = encrypted_fedavg(_encrypt_all(context, client_weights), [7, 7, 7])
    np.testing.assert_allclose(
        decrypt_model_weights(context, result), [3.0, -3.0], atol=ATOL
    )


def test_weighting_differs_from_unweighted_mean(context):
    client_weights = [[0.0], [10.0]]
    result = decrypt_model_weights(
        context, encrypted_fedavg(_encrypt_all(context, client_weights), [9, 1])
    )
    np.testing.assert_allclose(result, [1.0], atol=ATOL)
    assert abs(result[0] - 5.0) > 1.0


def test_scaling_all_counts_does_not_change_result(context):
    client_weights = [[0.2, 0.4], [0.6, 0.8], [1.0, 1.2]]
    small = decrypt_model_weights(
        context, encrypted_fedavg(_encrypt_all(context, client_weights), [1, 2, 3])
    )
    large = decrypt_model_weights(
        context,
        encrypted_fedavg(
            _encrypt_all(context, client_weights), [10**6, 2 * 10**6, 3 * 10**6]
        ),
    )
    np.testing.assert_allclose(small, large, atol=ATOL)


def test_client_order_does_not_matter(context):
    client_weights = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
    counts = [5, 10, 85]
    forward = decrypt_model_weights(
        context, encrypted_fedavg(_encrypt_all(context, client_weights), counts)
    )
    backward = decrypt_model_weights(
        context,
        encrypted_fedavg(_encrypt_all(context, client_weights[::-1]), counts[::-1]),
    )
    np.testing.assert_allclose(forward, backward, atol=ATOL)


def test_float_and_numpy_counts_are_accepted(context):
    client_weights = [[2.0], [4.0]]
    expected = _plain_fedavg(client_weights, [1, 3])
    for counts in ([1.0, 3.0], np.array([1, 3]), (np.int64(1), np.int64(3))):
        result = encrypted_fedavg(_encrypt_all(context, client_weights), counts)
        np.testing.assert_allclose(
            decrypt_model_weights(context, result), expected, atol=ATOL
        )


# ---- invalid input handling ---------------------------------------------

def test_empty_updates_raise(context):
    with pytest.raises(ValueError, match="No encrypted updates"):
        encrypted_fedavg([], [])


def test_length_mismatch_raises(context):
    updates = _encrypt_all(context, [[1.0], [2.0]])
    with pytest.raises(ValueError, match="equal length"):
        encrypted_fedavg(updates, [10])


@pytest.mark.parametrize("bad_counts", [[10, 0], [10, -5], [-1, -1]])
def test_non_positive_counts_raise(context, bad_counts):
    updates = _encrypt_all(context, [[1.0], [2.0]])
    with pytest.raises(ValueError, match="positive"):
        encrypted_fedavg(updates, bad_counts)


@pytest.mark.parametrize("bad_count", [float("nan"), float("inf")])
def test_non_finite_counts_raise(context, bad_count):
    updates = _encrypt_all(context, [[1.0], [2.0]])
    with pytest.raises(ValueError):
        encrypted_fedavg(updates, [10, bad_count])


@pytest.mark.parametrize("bad_count", ["10", None, True, [10]])
def test_non_numeric_counts_raise(context, bad_count):
    updates = _encrypt_all(context, [[1.0], [2.0]])
    with pytest.raises(TypeError):
        encrypted_fedavg(updates, [10, bad_count])


def test_mismatched_vector_sizes_raise(context):
    updates = _encrypt_all(context, [[1.0, 2.0, 3.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="same length"):
        encrypted_fedavg(updates, [1, 1])


@pytest.mark.parametrize("bad_update", [[0.1, 0.2], None, b"ciphertext", 1.0])
def test_non_ckks_updates_raise(context, bad_update):
    good = encrypt_model_weights(context, [0.1, 0.2])
    with pytest.raises(TypeError):
        encrypted_fedavg([good, bad_update], [1, 1])


def test_single_vector_instead_of_list_raises(context):
    update = encrypt_model_weights(context, [0.1, 0.2])
    with pytest.raises(TypeError):
        encrypted_fedavg(update, [1])


@pytest.mark.parametrize("bad", [None, "abc", 5])
def test_non_sequence_inputs_raise(context, bad):
    with pytest.raises(TypeError):
        encrypted_fedavg(bad, [1])
    with pytest.raises(TypeError):
        encrypted_fedavg([encrypt_model_weights(context, [1.0])], bad)
