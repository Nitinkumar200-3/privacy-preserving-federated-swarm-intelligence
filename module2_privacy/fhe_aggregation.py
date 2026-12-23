
"""
Module 2: Fully Homomorphic Encrypted Aggregation
"""

def encrypted_fedavg(encrypted_updates, sample_counts):
    """
    Perform weighted Federated Averaging
    directly on encrypted CKKS vectors.

    encrypted_updates: List of encrypted client updates
    sample_counts: Number of training samples per client
    """

    if not encrypted_updates:
        raise ValueError("No encrypted updates provided.")

    if len(encrypted_updates) != len(sample_counts):
        raise ValueError(
            "Updates and sample counts must have equal length."
        )

    if any(count <= 0 for count in sample_counts):
        raise ValueError("Sample counts must be positive.")

    total_samples = sum(sample_counts)

    weighted_sum = encrypted_updates[0] * sample_counts[0]

    for update, count in zip(
        encrypted_updates[1:],
        sample_counts[1:]
    ):
        weighted_sum += update * count

    encrypted_average = weighted_sum * (1.0 / total_samples)

    return encrypted_average
