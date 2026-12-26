
def calculate_participation(total_clients, participating_clients):
    if total_clients <= 0:
        return 0.0

    return (participating_clients / total_clients) * 100


def calculate_aggregation_success(successful_rounds, total_rounds):
    if total_rounds <= 0:
        return 0.0

    return (successful_rounds / total_rounds) * 100


def calculate_suspicious_rate(total_clients, suspicious_clients):
    """
    Calculate the percentage of suspicious clients.
    """

    if total_clients <= 0:
        return 0.0

    return (suspicious_clients / total_clients) * 100


def generate_training_metrics(
    total_clients,
    participating_clients,
    successful_rounds,
    total_rounds,
    suspicious_clients
):
    return {
        "participation_rate": calculate_participation(
            total_clients, participating_clients
        ),
        "aggregation_success_rate": calculate_aggregation_success(
            successful_rounds, total_rounds
        ),
        "suspicious_client_count": len(suspicious_clients),
        "suspicious_client_rate": calculate_suspicious_rate(
            total_clients, len(suspicious_clients)
        )
    }
