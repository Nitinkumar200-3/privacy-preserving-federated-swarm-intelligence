
"""
Module 2: Privacy Pipeline Benchmark

Reproducible micro-benchmark of the client-side privacy pipeline on
simulated client updates (Gaussian, fixed seed). For each update size
it measures:

    * baseline pipeline time  (validate + clip + noise)       "before"
    * optimized pipeline time (+ 8-bit quantization + Top-K)  "after"
    * quantization time, sparsification time (alone)
    * CKKS encryption time per client update (dense input)
    * encrypted FedAvg time over all clients
    * sizes: float64 / float32 dense update, compressed payload,
      serialized CKKS ciphertext

Timings are medians over ``--repeats`` runs (after one warm-up run),
reported per client update unless stated otherwise.

Usage (from the repository root):
    python module2_privacy/benchmark_pipeline.py
    python module2_privacy/benchmark_pipeline.py --sizes 1000 10000 --repeats 3 \
        --output module2_privacy/benchmark_results.json
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import tenseal as ts

try:
    from .encryption import create_encryption_context
    from .fhe_aggregation import encrypted_fedavg
    from .optimization import quantize_gradients, top_k_sparsify
    from .privacy_pipeline import PipelineConfig, encrypt_result, process_update
except ImportError:
    from encryption import create_encryption_context
    from fhe_aggregation import encrypted_fedavg
    from optimization import quantize_gradients, top_k_sparsify
    from privacy_pipeline import PipelineConfig, encrypt_result, process_update

EPSILON = 0.5
DELTA = 1e-5
MAX_NORM = 1.0
NUM_BITS = 8
SPARSITY = 0.9


def _median_ms(func, repeats):
    func()  # warm-up
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def environment():
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "tenseal": ts.__version__,
        "ckks": "poly_modulus_degree=8192, coeff_mod_bit_sizes=[60,40,40,60], scale=2**40",
    }


def run_benchmark(sizes=(1_000, 10_000, 100_000), num_clients=5, repeats=5,
                  seed=0, encrypt=True):
    baseline_cfg = PipelineConfig(max_norm=MAX_NORM, epsilon=EPSILON, delta=DELTA,
                                  num_bits=None, sparsity_ratio=None)
    optimized_cfg = PipelineConfig(max_norm=MAX_NORM, epsilon=EPSILON, delta=DELTA,
                                   num_bits=NUM_BITS, sparsity_ratio=SPARSITY)
    context = create_encryption_context() if encrypt else None
    counts = list(range(100, 100 * (num_clients + 1), 100))
    rows = []

    for size in sizes:
        data_rng = np.random.default_rng(seed + size)
        updates = [data_rng.normal(0.0, 0.01, size=size) for _ in range(num_clients)]

        def run(cfg):
            rng = np.random.default_rng(seed)
            return [process_update(u, cfg, rng) for u in updates]

        baseline_ms = _median_ms(lambda: run(baseline_cfg), repeats) / num_clients
        optimized_ms = _median_ms(lambda: run(optimized_cfg), repeats) / num_clients

        noisy = [r.update for r in run(baseline_cfg)]
        quant_ms = _median_ms(
            lambda: [quantize_gradients(x, NUM_BITS) for x in noisy], repeats
        ) / num_clients
        sparse_ms = _median_ms(
            lambda: [top_k_sparsify(x, SPARSITY) for x in noisy], repeats
        ) / num_clients

        results = run(optimized_cfg)
        rel_error = statistics.mean(
            float(np.linalg.norm(r.residual) / np.linalg.norm(r.update + r.residual))
            for r in results
        )

        row = {
            "size": size,
            "clients": num_clients,
            "baseline_pipeline_ms": baseline_ms,
            "optimized_pipeline_ms": optimized_ms,
            "quantization_ms": quant_ms,
            "sparsification_ms": sparse_ms,
            "dense_float64_bytes": size * 8,
            "dense_float32_bytes": size * 4,
            "payload_bytes": results[0].payload_nbytes,
            "kept_values": results[0].num_kept,
            "compression_relative_l2_error": rel_error,
        }

        if encrypt:
            encrypt_ms = _median_ms(
                lambda: [encrypt_result(context, r) for r in results], repeats
            ) / num_clients
            encrypted = [encrypt_result(context, r) for r in results]
            aggregate_ms = _median_ms(
                lambda: encrypted_fedavg(encrypted, counts), repeats
            )
            row.update({
                "encryption_ms": encrypt_ms,
                "fedavg_all_clients_ms": aggregate_ms,
                "ciphertext_bytes": len(encrypted[0].serialize()),
            })

        rows.append(row)

    return {
        "environment": environment(),
        "settings": {
            "epsilon": EPSILON, "delta": DELTA, "max_norm": MAX_NORM,
            "num_bits": NUM_BITS, "sparsity_ratio": SPARSITY,
            "repeats": repeats, "seed": seed,
            "update_distribution": "normal(0, 0.01)",
        },
        "results": rows,
    }


def _fmt_bytes(n):
    for unit in ("B", "KB", "MB"):
        if n < 1024 or unit == "MB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def format_table(report):
    lines = [
        "| Size | Baseline (ms) | Optimized (ms) | Quantize (ms) | Top-K (ms) "
        "| Encrypt (ms) | FedAvg all (ms) | float64 | Payload | Ciphertext | Rel. L2 error |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['size']:,} | {r['baseline_pipeline_ms']:.3f} "
            f"| {r['optimized_pipeline_ms']:.3f} | {r['quantization_ms']:.3f} "
            f"| {r['sparsification_ms']:.3f} "
            f"| {r.get('encryption_ms', float('nan')):.2f} "
            f"| {r.get('fedavg_all_clients_ms', float('nan')):.2f} "
            f"| {_fmt_bytes(r['dense_float64_bytes'])} "
            f"| {_fmt_bytes(r['payload_bytes'])} "
            f"| {_fmt_bytes(r.get('ciphertext_bytes', 0))} "
            f"| {r['compression_relative_l2_error']:.3f} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-encrypt", action="store_true")
    parser.add_argument("--output", help="optional path for a JSON report")
    args = parser.parse_args(argv)

    report = run_benchmark(args.sizes, args.clients, args.repeats, args.seed,
                           encrypt=not args.no_encrypt)

    print(json.dumps(report["environment"], indent=2))
    print(json.dumps(report["settings"]))
    print(format_table(report))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
