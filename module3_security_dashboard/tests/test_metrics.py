
from metrics import (
    calculate_participation,
    calculate_aggregation_success,
    calculate_suspicious_rate,
    generate_training_metrics
)


def test_participation():
    result = calculate_participation(10, 8)
    assert result == 80.0


def test_aggregation_success():
    result = calculate_aggregation_success(9, 10)
    assert result == 90.0


def test_suspicious_rate():
    result = calculate_suspicious_rate(10, 2)
    assert result == 20.0


def test_training_metrics():

    suspicious_clients = [
        {"client_id": "client_04"},
        {"client_id": "client_05"}
    ]

    result = generate_training_metrics(
        total_clients=10,
        participating_clients=8,
        successful_rounds=9,
        total_rounds=10,
        suspicious_clients=suspicious_clients
    )

    assert result["participation_rate"] == 80.0
    assert result["aggregation_success_rate"] == 90.0
    assert result["suspicious_client_count"] == 2
    assert result["suspicious_client_rate"] == 20.0


if __name__ == "__main__":

    test_participation()
    test_aggregation_success()
    test_suspicious_rate()
    test_training_metrics()

    print("All 4 Metrics Tests Passed!")
