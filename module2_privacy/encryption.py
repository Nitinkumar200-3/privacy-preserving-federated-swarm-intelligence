
"""
Module 2: Privacy-Preserving Encryption
Fully Homomorphic Encryption using TenSEAL.

CKKS is an approximate scheme: decrypted values match the originals
only up to a small numerical error (about 1e-6 with these parameters),
so compare results with a tolerance, never with exact equality.

Security note: the context returned by ``create_encryption_context``
holds the SECRET KEY. Never serialize it with its secret key, log it,
or send it to the aggregation server. A server that only aggregates
needs a public copy (``context.copy()`` then ``make_context_public()``).
"""

import math
import numbers

import tenseal as ts


def _validate_weights(weights):
    """
    Check that ``weights`` is a non-empty, flat sequence of finite
    real numbers and return it as a list of floats.

    Raises:
        TypeError: if ``weights`` is not a flat numeric sequence.
        ValueError: if it is empty or contains NaN or infinity.
    """

    if weights is None or isinstance(weights, (str, bytes, dict)):
        raise TypeError(
            "Model weights must be a flat sequence of numbers "
            f"(list, tuple or 1-D array), got {type(weights).__name__}."
        )

    try:
        values = list(weights)
    except TypeError:
        raise TypeError(
            "Model weights must be a flat sequence of numbers "
            f"(list, tuple or 1-D array), got {type(weights).__name__}."
        ) from None

    if not values:
        raise ValueError("Model weights must not be empty.")

    cleaned = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(
                f"Model weight at index {index} is not a real number "
                f"(got {type(value).__name__})."
            )
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(
                f"Model weight at index {index} is not finite (NaN or inf)."
            )
        cleaned.append(value)

    return cleaned


def create_encryption_context():
    """
    Create a CKKS encryption context.
    CKKS supports approximate arithmetic on encrypted numbers.

    Parameters:
        poly_modulus_degree = 8192 -> 4096 slots per ciphertext
        coeff_mod_bit_sizes = [60, 40, 40, 60] -> 2 multiplication levels
        global_scale = 2**40

    Two multiplication levels are enough for ``encrypted_fedavg``
    (scale each client update, then divide by the total).

    Returns:
        tenseal.Context: a PRIVATE context (it contains the secret key).
    """

    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60]
    )

    context.global_scale = 2**40
    context.generate_galois_keys()
    context.generate_relin_keys()

    return context


def encrypt_model_weights(context, weights):
    """
    Encrypt model weights using CKKS.

    Args:
        context: a TenSEAL CKKS context (private or public).
        weights: flat sequence of finite real numbers (list, tuple or
            1-D numpy array). Flatten multi-dimensional tensors first.

    Returns:
        tenseal.CKKSVector: the encrypted weights.

    Raises:
        TypeError: if ``context`` is not a TenSEAL context or the
            weights are not a flat numeric sequence.
        ValueError: if the weights are empty or contain NaN or infinity.
    """

    if not isinstance(context, ts.Context):
        raise TypeError(
            "context must be a tenseal.Context, "
            f"got {type(context).__name__}."
        )

    values = _validate_weights(weights)

    encrypted_weights = ts.ckks_vector(
        context,
        values
    )

    return encrypted_weights


def decrypt_model_weights(context, encrypted_weights):
    """
    Decrypt encrypted model weights.

    Args:
        context: kept for API compatibility. Decryption uses the
            context attached to ``encrypted_weights``, which must hold
            the secret key.
        encrypted_weights: a tenseal.CKKSVector.

    Returns:
        list[float]: the approximately recovered weights.

    Raises:
        TypeError: if ``encrypted_weights`` is not a CKKSVector.
        ValueError: if the vector's context holds no secret key
            (for example, a public context on the aggregation server).
    """

    if not isinstance(encrypted_weights, ts.CKKSVector):
        raise TypeError(
            "encrypted_weights must be a tenseal.CKKSVector, "
            f"got {type(encrypted_weights).__name__}."
        )

    if not encrypted_weights.context().is_private():
        raise ValueError(
            "Cannot decrypt: the vector's context holds no secret key. "
            "Only the key holder can decrypt."
        )

    decrypted_weights = encrypted_weights.decrypt()

    return decrypted_weights


if __name__ == "__main__":

    # Create encryption context
    context = create_encryption_context()

    # Sample model weights
    model_weights = [0.25, 0.50, 0.75, 1.00]

    # Encrypt weights
    encrypted = encrypt_model_weights(
        context,
        model_weights
    )

    # Decrypt weights
    decrypted = decrypt_model_weights(
        context,
        encrypted
    )

    print("Original Model Weights:", model_weights)
    print("Decrypted Model Weights:", decrypted)
    print("Encryption and Decryption Successful!")
