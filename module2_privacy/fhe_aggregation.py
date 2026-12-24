
"""
Module 2: Fully Homomorphic Encrypted Aggregation

Weighted Federated Averaging (FedAvg) computed directly on CKKS
ciphertexts, so the aggregation server never sees an individual
client's model update in plaintext:

    average = sum_k (n_k * w_k) / sum_k n_k

where w_k is client k's encrypted update and n_k its (plaintext)
number of training samples.

Notes:
    * The server only needs a PUBLIC context (no secret key) to run
      ``encrypted_fedavg``. Decryption is done by the key holder.
    * Sample counts are treated as public metadata: they are used in
      plaintext to weight the encrypted updates.
    * All updates must be encrypted under the same context and have
      the same length.
    * CKKS is approximate: expect errors around 1e-6 relative to the
      plaintext average with the parameters in ``encryption.py``.
"""

import math
import numbers

import tenseal as ts


def _validate_inputs(encrypted_updates, sample_counts):
    """
    Validate the inputs of ``encrypted_fedavg`` and return them as lists.

    Raises:
        TypeError: wrong container or element types.
        ValueError: empty input, length mismatch, non-positive or
            non-finite sample counts, or updates of different sizes.
    """

    if encrypted_updates is None or isinstance(
        encrypted_updates, (str, bytes, ts.CKKSVector)
    ):
        raise TypeError(
            "encrypted_updates must be a list of tenseal.CKKSVector."
        )

    if sample_counts is None or isinstance(sample_counts, (str, bytes)):
        raise TypeError("sample_counts must be a list of numbers.")

    try:
        updates = list(encrypted_updates)
        counts = list(sample_counts)
    except TypeError:
        raise TypeError(
            "encrypted_updates and sample_counts must be sequences."
        ) from None

    if not updates:
        raise ValueError("No encrypted updates provided.")

    if len(updates) != len(counts):
        raise ValueError(
            "Updates and sample counts must have equal length."
        )

    for index, update in enumerate(updates):
        if not isinstance(update, ts.CKKSVector):
            raise TypeError(
                f"Update at index {index} is not a tenseal.CKKSVector "
                f"(got {type(update).__name__})."
            )

    cleaned_counts = []
    for index, count in enumerate(counts):
        if isinstance(count, bool) or not isinstance(count, numbers.Real):
            raise TypeError(
                f"Sample count at index {index} is not a number "
                f"(got {type(count).__name__})."
            )
        if not math.isfinite(count):
            raise ValueError(
                f"Sample count at index {index} is not finite."
            )
        if count <= 0:
            raise ValueError("Sample counts must be positive.")
        # TenSEAL only treats Python int/float as scalars; numpy
        # scalars (e.g. np.int64) would be misread as 0-D tensors.
        cleaned_counts.append(float(count))

    expected_size = updates[0].size()
    for index, update in enumerate(updates[1:], start=1):
        if update.size() != expected_size:
            raise ValueError(
                f"Update at index {index} has size {update.size()}, "
                f"expected {expected_size}. All client updates must "
                "have the same length."
            )

    return updates, cleaned_counts


def encrypted_fedavg(encrypted_updates, sample_counts):
    """
    Perform weighted Federated Averaging
    directly on encrypted CKKS vectors.

    Args:
        encrypted_updates: list of tenseal.CKKSVector, one per client,
            all of the same size and encrypted under the same context.
        sample_counts: number of training samples per client
            (positive, finite numbers), in the same order.

    Returns:
        tenseal.CKKSVector: the encrypted weighted average. Decrypt it
        with ``encryption.decrypt_model_weights`` (key holder only).

    Raises:
        TypeError: if the inputs have the wrong types.
        ValueError: if the inputs are empty, of different lengths,
            contain non-positive counts or updates of different sizes.
    """

    encrypted_updates, sample_counts = _validate_inputs(
        encrypted_updates, sample_counts
    )

    total_samples = sum(sample_counts)

    weighted_sum = encrypted_updates[0] * sample_counts[0]

    for update, count in zip(
        encrypted_updates[1:],
        sample_counts[1:]
    ):
        weighted_sum += update * count

    encrypted_average = weighted_sum * (1.0 / total_samples)

    return encrypted_average


if __name__ == "__main__":
    # Demonstration with three simulated clients and synthetic weights.
    import numpy as np

    from encryption import (
        create_encryption_context,
        decrypt_model_weights,
        encrypt_model_weights,
    )

    # Key holder: creates the private context (keeps the secret key).
    private_context = create_encryption_context()

    # Server: receives only a public copy (no secret key).
    public_context = private_context.copy()
    public_context.make_context_public()

    client_weights = [
        [0.10, 0.20, 0.30, 0.40],
        [0.50, 0.60, 0.70, 0.80],
        [0.90, 1.00, 1.10, 1.20],
    ]
    client_samples = [100, 300, 600]

    # Clients encrypt locally and send serialized ciphertexts.
    payloads = [
        encrypt_model_weights(private_context, w).serialize()
        for w in client_weights
    ]

    # Server aggregates on ciphertexts using the public context only.
    server_updates = [
        ts.ckks_vector_from(public_context, p) for p in payloads
    ]
    encrypted_avg = encrypted_fedavg(server_updates, client_samples)

    # Key holder decrypts the aggregate only.
    result = decrypt_model_weights(
        private_context,
        ts.ckks_vector_from(private_context, encrypted_avg.serialize()),
    )

    expected = np.average(
        np.array(client_weights), axis=0, weights=client_samples
    )
    max_error = float(np.max(np.abs(np.array(result) - expected)))

    print("Clients:", len(client_weights))
    print("Sample counts:", client_samples)
    print("Server context has secret key:", public_context.is_private())
    print("Expected (plaintext) average:", np.round(expected, 6).tolist())
    print("Decrypted encrypted average: ", np.round(result, 6).tolist())
    print(f"Max absolute error: {max_error:.2e}")
