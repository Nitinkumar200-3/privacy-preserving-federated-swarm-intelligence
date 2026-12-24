
from metrics import (
    calculate_participation,
    calculate_aggregation_success,
    generate_training_metrics
)


def test_participation():
    result = calculate_participation(10, 8)
    assert result == 80.0


def test_aggregation_success():
    result = calculate_aggregation_success(9, 10)
    assert result == 90.0


def test_training_metrics():
    result = generate_training_metrics(
        total_clients=10,
        participating_clients=8,
        successful_rounds=9,
        total_rounds=10,
        suspicious_clients=["client_03"]
    )

    assert result["participation_rate"] == 80.0
    assert result["aggregation_success_rate"] == 90.0
    assert result["suspicious_client_count"] == 1


if __name__ == "__main__":
    test_participation()
    test_aggregation_success()
    test_training_metrics()
    print("All metrics tests passed!")
