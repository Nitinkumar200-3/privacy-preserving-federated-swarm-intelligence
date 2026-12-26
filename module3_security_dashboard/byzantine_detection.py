
def detect_suspicious_clients(client_metadata):
    """
    Detect suspicious clients using privacy-preserving metadata.

    This is metadata-based anomaly validation.
    It does not inspect encrypted model updates or
    prove actual Byzantine malicious behavior.
    """

    suspicious_clients = []

    for client in client_metadata:

        reasons = []

        # Validate client ID
        if not client.get("client_id"):
            reasons.append("Missing client ID")

        # Validate round ID
        if client.get("round_id") is None:
            reasons.append("Missing round ID")

        # Validate encryption status
        if client.get("encryption_status") != "success":
            reasons.append("Encryption validation failed")

        # Validate submission status
        if client.get("submission_status") != "success":
            reasons.append("Submission failed")

        # Validate update dimension
        dimension = client.get("update_dimension")

        if (
            not isinstance(dimension, int)
            or isinstance(dimension, bool)
            or dimension <= 0
        ):
            reasons.append("Invalid update dimension")

        # Validate training duration
        duration = client.get("training_duration")

        if (
            not isinstance(duration, (int, float))
            or isinstance(duration, bool)
            or duration <= 0
        ):
            reasons.append("Invalid training duration")

        # Add suspicious client report
        if reasons:
            suspicious_clients.append({
                "client_id": client.get("client_id"),
                "round_id": client.get("round_id"),
                "status": "suspicious",
                "reasons": reasons
            })

    return suspicious_clients
