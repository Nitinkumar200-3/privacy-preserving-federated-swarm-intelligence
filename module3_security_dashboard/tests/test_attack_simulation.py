
from attack_simulation import (
    simulate_client_behavior,
    generate_attack_report
)

from byzantine_detection import detect_suspicious_clients


def test_attack_simulation():

    clients = simulate_client_behavior()

    suspicious = detect_suspicious_clients(clients)

    print("\nTotal Clients:", len(clients))
    print("Suspicious Clients:", len(suspicious))

    for client in suspicious:
        print(
            client["client_id"],
            "->",
            client["reasons"]
        )

    # Basic validation
    assert len(clients) == 5
    assert len(suspicious) == 2

    suspicious_ids = [
        client["client_id"] for client in suspicious
    ]

    assert "client_04" in suspicious_ids
    assert "client_05" in suspicious_ids

    # Generate attack simulation report
    report = generate_attack_report(clients, suspicious)

    print("\nAttack Simulation Report:")
    print(report)

    # Report validation
    assert report["total_clients"] == 5
    assert report["normal_clients"] == 3
    assert report["suspicious_clients"] == 2

    assert "client_04" in report["suspicious_client_ids"]
    assert "client_05" in report["suspicious_client_ids"]


if __name__ == "__main__":
    test_attack_simulation()
    print("\nAttack simulation test passed!")
