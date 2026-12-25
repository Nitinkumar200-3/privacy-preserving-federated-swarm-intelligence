
from benchmarking import (
    calculate_communication_overhead,
    calculate_training_time,
    generate_benchmark_report
)


def test_benchmarking():

    # Test communication overhead
    overhead = calculate_communication_overhead(500, 300)

    assert overhead == 800

    # Test training time
    training_time = calculate_training_time(10, 25)

    assert training_time == 15

    # Test benchmark report
    report = generate_benchmark_report(
        federated_training_time=20,
        centralized_training_time=15,
        communication_overhead_kb=800
    )

    assert report["federated_training_time"] == 20
    assert report["centralized_training_time"] == 15
    assert report["communication_overhead_kb"] == 800

    print("\nBenchmarking Test Results:")
    print("Communication Overhead:", overhead, "KB")
    print("Training Time:", training_time, "seconds")
    print("Benchmark Report:", report)


if __name__ == "__main__":
    test_benchmarking()
    print("\nAll Benchmarking Tests Passed!")


