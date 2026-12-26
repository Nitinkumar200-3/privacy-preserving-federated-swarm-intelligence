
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

    assert len(result) == 0


def test_invalid_encryption():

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
    assert "Encryption validation failed" in result[0]["reasons"]


def test_missing_client_id():

    clients = [
        {
            "round_id": 1,
            "encryption_status": "success",
            "submission_status": "success",
            "update_dimension": 10,
            "training_duration": 5
        }
    ]

    result = detect_suspicious_clients(clients)

    assert len(result) == 1
    assert "Missing client ID" in result[0]["reasons"]


def test_invalid_update_dimension():

    clients = [
        {
            "client_id": "client_04",
            "round_id": 1,
            "encryption_status": "success",
            "submission_status": "success",
            "update_dimension": 0,
            "training_duration": 5
        }
    ]

    result = detect_suspicious_clients(clients)

    assert len(result) == 1
    assert "Invalid update dimension" in result[0]["reasons"]


def test_invalid_training_duration():

    clients = [
        {
            "client_id": "client_05",
            "round_id": 1,
            "encryption_status": "success",
            "submission_status": "success",
            "update_dimension": 10,
            "training_duration": -5
        }
    ]

    result = detect_suspicious_clients(clients)

    assert len(result) == 1
    assert "Invalid training duration" in result[0]["reasons"]


def test_missing_round_id():

    clients = [
        {
            "client_id": "client_06",
            "encryption_status": "success",
            "submission_status": "success",
            "update_dimension": 10,
            "training_duration": 5
        }
    ]

    result = detect_suspicious_clients(clients)

    assert len(result) == 1
    assert "Missing round ID" in result[0]["reasons"]


if __name__ == "__main__":

    test_valid_client()
    test_invalid_encryption()
    test_missing_client_id()
    test_invalid_update_dimension()
    test_invalid_training_duration()
    test_missing_round_id()

    print("All 6 Advanced Byzantine Detection Tests Passed!")
