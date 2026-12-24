
def detect_suspicious_clients(client_metadata):
    """
    Detect suspicious clients using privacy-preserving metadata.

    No raw datasets or unencrypted model updates are used.
    """

    suspicious_clients = []

    for client in client_metadata:

        reasons = []

        if client.get("encryption_status") != "success":
            reasons.append("Encryption validation failed")

        if client.get("submission_status") != "success":
            reasons.append("Submission failed")

        if client.get("update_dimension", 0) <= 0:
            reasons.append("Invalid update dimension")

        if client.get("training_duration", 0) <= 0:
            reasons.append("Invalid training duration")

        if reasons:
            suspicious_clients.append({
                "client_id": client.get("client_id"),
                "round_id": client.get("round_id"),
                "status": "suspicious",
                "reasons": reasons
            })

    return suspicious_clients
