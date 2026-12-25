
def simulate_client_behavior():
    """
    Simulate normal and abnormal federated learning clients.
    Uses sample metadata only; no private data is involved.
    """

    clients = [
        {
            "client_id": "client_01",
            "round_id": 1,
            "encryption_status": "success",
            "submission_status": "success",
            "update_dimension": 10,
            "training_duration": 5
        },
        {
            "client_id": "client_02",
            "round_id": 1,
            "encryption_status": "success",
            "submission_status": "success",
            "update_dimension": 10,
            "training_duration": 6
        },
        {
            "client_id": "client_03",
            "round_id": 1,
            "encryption_status": "success",
            "submission_status": "success",
            "update_dimension": 10,
            "training_duration": 4
        },
        {
            "client_id": "client_04",
            "round_id": 1,
            "encryption_status": "failed",
            "submission_status": "success",
            "update_dimension": 10,
            "training_duration": 5
        },
        {
            "client_id": "client_05",
            "round_id": 1,
            "encryption_status": "success",
            "submission_status": "failed",
            "update_dimension": 0,
            "training_duration": 5
        }
    ]

    return clients


if __name__ == "__main__":
    simulated_clients = simulate_client_behavior()

    print("Total Simulated Clients:", len(simulated_clients))

    for client in simulated_clients:
        print(client)
def generate_attack_report(clients, suspicious_clients):
    return {
        "total_clients": len(clients),
        "normal_clients": len(clients) - len(suspicious_clients),
        "suspicious_clients": len(suspicious_clients),
        "suspicious_client_ids": [
            client["client_id"]
            for client in suspicious_clients
        ]
    }