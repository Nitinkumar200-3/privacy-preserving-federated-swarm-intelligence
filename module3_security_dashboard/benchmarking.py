
def calculate_communication_overhead(
    total_data_sent_kb,
    total_data_received_kb
):
    """
    Calculate total communication overhead in KB.
    """

    if total_data_sent_kb < 0 or total_data_received_kb < 0:
        raise ValueError("Data transfer values cannot be negative")

    return total_data_sent_kb + total_data_received_kb


def calculate_training_time(start_time, end_time):
    """
    Calculate training time in seconds.
    """

    if end_time < start_time:
        raise ValueError("End time cannot be earlier than start time")

    return end_time - start_time


def generate_benchmark_report(
    federated_training_time,
    centralized_training_time,
    communication_overhead_kb
):
    """
    Generate a basic training performance report.
    """

    if federated_training_time < 0:
        raise ValueError("Federated training time cannot be negative")

    if centralized_training_time < 0:
        raise ValueError("Centralized training time cannot be negative")

    if communication_overhead_kb < 0:
        raise ValueError("Communication overhead cannot be negative")

    return {
        "federated_training_time": federated_training_time,
        "centralized_training_time": centralized_training_time,
        "communication_overhead_kb": communication_overhead_kb
    }
