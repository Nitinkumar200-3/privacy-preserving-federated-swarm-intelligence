import numpy as np


def federated_average(client_updates):
    """
    Aggregate client model parameters using weighted FedAvg.
    """

    if not client_updates:
        raise ValueError("No client updates received.")

    total_samples = sum(
        update["samples"] for update in client_updates
    )

    if total_samples <= 0:
        raise ValueError("Total samples must be positive.")

    avg_weights = sum(
        update["weights"] * update["samples"]
        for update in client_updates
    ) / total_samples

    avg_bias = sum(
        update["bias"] * update["samples"]
        for update in client_updates
    ) / total_samples

    return {
        "weights": avg_weights,
        "bias": avg_bias,
        "total_samples": total_samples
    }