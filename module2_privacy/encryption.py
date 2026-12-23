
"""
Module 2: Privacy-Preserving Encryption
Fully Homomorphic Encryption using TenSEAL.
"""

import tenseal as ts


def create_encryption_context():
    """
    Create a CKKS encryption context.
    CKKS supports approximate arithmetic on encrypted numbers.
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
    """

    encrypted_weights = ts.ckks_vector(
        context,
        weights
    )

    return encrypted_weights


def decrypt_model_weights(context, encrypted_weights):
    """
    Decrypt encrypted model weights.
    """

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
