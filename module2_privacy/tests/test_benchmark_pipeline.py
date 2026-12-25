"""Smoke test: the benchmark runs and reports consistent fields."""

from benchmark_pipeline import format_table, run_benchmark


def test_benchmark_smoke():
    report = run_benchmark(sizes=(64, 256), num_clients=2, repeats=1, seed=0)
    assert {"environment", "settings", "results"} <= report.keys()
    assert report["environment"]["tenseal"]
    assert len(report["results"]) == 2
    for row in report["results"]:
        for key in ("baseline_pipeline_ms", "optimized_pipeline_ms",
                    "quantization_ms", "sparsification_ms", "encryption_ms",
                    "fedavg_all_clients_ms"):
            assert row[key] >= 0
        assert row["payload_bytes"] < row["dense_float64_bytes"]
        assert row["ciphertext_bytes"] > 0
        assert 0 <= row["compression_relative_l2_error"] <= 1
    assert "| 64 |" in format_table(report)


def test_benchmark_without_encryption():
    report = run_benchmark(sizes=(32,), num_clients=1, repeats=1, encrypt=False)
    assert "encryption_ms" not in report["results"][0]
