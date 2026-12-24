
from byzantine_detection import detect_suspicious_clients


def test_valid_client():
    clients = [
        {
            "client_id": "client_01",
            "round_id": 1,
            "encryption_status": "success",
            "submission_status": "success",
            "update_dimension": 10,
            "training_duration": 5
        }
    ]

    result = detect_suspicious_clients(clients)

    assert result == []


def test_suspicious_client():
    clients = [
        {
            "client_id": "client_02",
            "round_id": 1,
            "encryption_status": "failed",
            "submission_status": "success",
            "update_dimension": 10,
            "training_duration": 5
        }
    ]

    result = detect_suspicious_clients(clients)

    assert len(result) == 1
    assert result[0]["status"] == "suspicious"


if __name__ == "__main__":
    test_valid_client()
    test_suspicious_client()
    print("All Byzantine detection tests passed!")
