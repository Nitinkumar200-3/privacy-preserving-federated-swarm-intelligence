# Module 2: Privacy-Preserving Encryption & Optimization

## Objective
Implement privacy-preserving mechanisms for federated learning.

## Components
- Fully Homomorphic Encryption (FHE)
- TenSEAL Integration
- Secure Aggregation
- Gradient Quantization
- Gradient Sparsification
- Differential Privacy
- Testing and Validation

## Current Progress

| Component | File | Status |
|---|---|---|
| CKKS encryption / decryption (TenSEAL) | `encryption.py` | Implemented and tested |
| Encrypted weighted FedAvg | `fhe_aggregation.py` | Implemented and tested |
| Input validation and error handling | `encryption.py`, `fhe_aggregation.py` | Implemented and tested |
| Differential privacy (clipping + Gaussian noise) | `differential_privacy.py` | Implemented and tested (formal privacy accounting pending) |
| Gradient quantization (symmetric uniform, 2-32 bits) | `optimization.py` | Implemented and tested |
| Gradient sparsification (Top-K) | `optimization.py` | Implemented and tested |
| Client privacy pipeline (clip, noise, quantize, sparsify, CKKS input) | `privacy_pipeline.py` | Implemented and tested (integration) |
| Performance benchmark | `benchmark_pipeline.py` | Implemented; results below |
| FHE key management (public/secret separation, server-side encrypted aggregation, aggregate-only decryption) | `key_management.py` | Prototype implemented and tested; not production-ready |
| Unit and integration tests | `tests/` | 361 tests, all passing locally |

## Implemented Features

### `encryption.py`: CKKS encryption
- `create_encryption_context()`: CKKS context with `poly_modulus_degree=8192`
  (4096 slots per ciphertext), `coeff_mod_bit_sizes=[60, 40, 40, 60]`
  (2 multiplication levels), `global_scale=2**40`, Galois and relinearization keys.
- `encrypt_model_weights(context, weights)`: encrypts a flat list, tuple or
  1-D numpy array of finite numbers into a `tenseal.CKKSVector`.
  Longer vectors (more than 4096 values) are split over several ciphertexts automatically.
- `decrypt_model_weights(context, encrypted_weights)`: decrypts a
  `CKKSVector`. It fails with a clear error if the vector's context has no secret key.

### `fhe_aggregation.py`: encrypted Federated Averaging
- `encrypted_fedavg(encrypted_updates, sample_counts)` computes
  `sum_k(n_k * w_k) / sum_k(n_k)` directly on ciphertexts.
- The server only needs a **public** context (no secret key) to aggregate.
- Sample counts are treated as public metadata and used in plaintext.
- Accepts Python and numpy numeric sample counts.

### Error handling
| Input problem | Error |
|---|---|
| Empty weights / no client updates | `ValueError` |
| NaN or infinite weights or sample counts | `ValueError` |
| Zero or negative sample counts | `ValueError` |
| Number of updates ≠ number of sample counts | `ValueError` |
| Client updates of different lengths | `ValueError` |
| Decrypting without the secret key | `ValueError` |
| Non-numeric / nested / boolean weights or counts | `TypeError` |
| Update that is not a `tenseal.CKKSVector` | `TypeError` |
| Context that is not a `tenseal.Context` | `TypeError` |

### Accuracy
CKKS is an approximate scheme. With the parameters above, decrypted results
differ from the plaintext values by about 1e-6. Tests use a tolerance of `1e-4`.

## Security Notes
- The context from `create_encryption_context()` contains the **secret key**.
  Never send it to the aggregation server, log it, or serialize it with its secret key.
- Give the server a public copy:
  ```python
  public_context = private_context.copy()
  public_context.make_context_public()
  ```
- Only the encrypted aggregate should be decrypted, never individual client updates.
- Encryption hides the update values from the server, but the *decrypted
  aggregate* can still leak information. Differential privacy (`differential_privacy.py`) reduces this risk.

## Requirements
- Python 3.12 (tested on 3.12.0)
- `tenseal` (tested with 0.3.18)
- `numpy` (tested with 1.26.4)
- `pytest` (tested with 9.1.1), for the tests

```bash
pip install tenseal numpy pytest
```

## Running the Tests
From the repository root:

```bash
python -m pytest module2_privacy/tests -v
```

Test files:
- `tests/test_encryption.py`: CKKS encrypt/decrypt round trips, randomized
  ciphertexts, wrong-key and public-context decryption, invalid inputs.
- `tests/test_fhe_aggregation.py`: aggregation with 1, 2, 5 and 10 simulated
  clients, server-side aggregation with a public context, known-value weighted
  averages, order and scale invariance, vectors larger than one ciphertext,
  invalid inputs.
- `tests/test_differential_privacy.py`: gradient clipping, noise scale,
  Gaussian noise output, invalid privacy parameters.
- `tests/test_optimization.py`: quantization correctness, bit widths 2-32,
  negative and zero values, Top-K correctness, shape preservation, invalid inputs.
- `tests/test_privacy_pipeline.py`: end-to-end pipeline integration (see below).
- `tests/test_benchmark_pipeline.py`: benchmark smoke test.
- `tests/test_key_management.py`: public/secret context separation, serialization,
  invalid and incompatible contexts and ciphertexts, permitted metadata,
  server-side aggregation without a secret key, unauthorized decryption,
  secret-key storage, regression of existing functions.

Latest local result (all Module 2 tests, `python -m pytest module2_privacy/tests/ -v`):
`361 passed` (encryption 29, aggregation 34, differential privacy 6,
optimization 106, privacy pipeline 73, benchmark 2, key management 111).

## Demo: Sample Input / Output

```bash
python module2_privacy/encryption.py
python module2_privacy/fhe_aggregation.py
```

The aggregation demo uses 3 simulated clients with synthetic weights:

| Client | Weights | Samples |
|---|---|---|
| 1 | `[0.10, 0.20, 0.30, 0.40]` | 100 |
| 2 | `[0.50, 0.60, 0.70, 0.80]` | 300 |
| 3 | `[0.90, 1.00, 1.10, 1.20]` | 600 |

Flow: clients encrypt, the server aggregates with a public context, and the key holder decrypts the aggregate.

Actual output:
```text
Clients: 3
Sample counts: [100, 300, 600]
Server context has secret key: False
Expected (plaintext) average: [0.7, 0.8, 0.9, 1.0]
Decrypted encrypted average:  [0.700001, 0.800001, 0.900001, 1.000001]
Max absolute error: 8.05e-07
```
(The last digits of the error change from run to run because CKKS encryption is randomized.)

## Usage Example

```python
from encryption import create_encryption_context, encrypt_model_weights, decrypt_model_weights
from fhe_aggregation import encrypted_fedavg

ctx = create_encryption_context()
updates = [encrypt_model_weights(ctx, w) for w in ([0.1, 0.2], [0.3, 0.4])]
encrypted_avg = encrypted_fedavg(updates, sample_counts=[10, 30])
print(decrypt_model_weights(ctx, encrypted_avg))  # ~[0.25, 0.35]
```

## Remaining Tasks
- [x] Differential privacy (`differential_privacy.py`): L2 clipping and Gaussian noise.
- [ ] Differential privacy: formal privacy accounting across rounds.
- [x] Gradient quantization and sparsification (`optimization.py`).
- [ ] Error feedback (carry the sparsification residual into the next round).
- [x] Client pipeline combining DP, compression and CKKS input (`privacy_pipeline.py`).
- [ ] Remaining pipeline integration tasks: see "Remaining Integration Tasks" in the
      Privacy Pipeline section.
- [x] Key management: public/secret context separation and serialization (`key_management.py`).
- [x] Detect updates encrypted under a different key (key fingerprints in envelopes) and incompatible parameters or ciphertexts.
- [ ] Key-management integration requirements: see the Key Management section.
- [ ] Integration with Module 1 (client training) and Module 3 (swarm / orchestration) interfaces.
- [ ] Performance benchmarks (encryption time, ciphertext size, aggregation time vs. number of clients).

## Differential Privacy

Implemented basic Differential Privacy mechanisms:

- L2 Gradient Clipping
- Gaussian Noise Addition
- Epsilon and Delta Configuration
- Noise Scale Calculation
- Input Validation and Error Handling

### Testing

Run Differential Privacy tests:

```bash
python -m pytest module2_privacy/tests/test_differential_privacy.py -v
```

Test Results:
- 6 test cases passed.
- Gradient clipping validated.
- Gaussian noise generation validated.
- Invalid privacy parameter handling validated.

Note: Formal privacy accounting and end-to-end
privacy guarantees are pending.

## Gradient Quantization and Sparsification (`optimization.py`)

### Quantization: symmetric uniform
- `quantize_gradients(gradients, num_bits=8)` returns `(levels, scale)`:
  ```text
  q_max  = 2**(num_bits - 1) - 1
  scale  = max(|x|) / q_max
  levels = clip(round(x / scale), -q_max, q_max)
  ```
- `dequantize_gradients(levels, scale)` returns `levels * scale` (float64).
- Bit width is configurable from 2 to 32. Levels are stored in the smallest
  signed integer type that fits: `int8` up to 8 bits, `int16` up to 16, `int32` up to 32.
- Zero maps exactly to level 0, and negative values keep their sign.
  The grid is symmetric (`quantize(-x) == -quantize(x)`).
- All-zero input: levels are all 0 and the scale is `1.0`, so nothing is divided by zero.
- Error bound: each restored value is within `scale / 2` of the original.
- Works on arrays of any shape. The output has the input's shape, and the input is not modified.
- 2-bit quantization gives ternary levels `{-1, 0, 1}`.

### Sparsification: Top-K by magnitude
- `top_k_sparsify(gradients, sparsity_ratio=0.9)` returns `(sparse, mask)`:
  keeps the `k = max(1, ceil(n * (1 - sparsity_ratio)))` largest-magnitude
  entries and sets the rest to zero.
- `sparsity_ratio` is the fraction of entries dropped, in `[0, 1)`.
  `0` keeps everything. At least one entry is always kept.
- Top-K is chosen across the whole tensor (not per row), and the output
  `sparse` and boolean `mask` have the input's shape.
- Negative values are ranked by magnitude. Ties are broken by position
  (earlier entries win), so results are deterministic.
- `gradients - sparse` is the dropped residual, for future error feedback.

### Error handling
| Input problem | Error |
|---|---|
| Empty gradients or empty quantized levels | `ValueError` |
| NaN or infinite gradients | `ValueError` |
| `num_bits` outside 2-32 | `ValueError` |
| `sparsity_ratio` outside `[0, 1)`, NaN or infinite | `ValueError` |
| `scale` zero, negative, NaN or infinite | `ValueError` |
| `None`, strings, booleans, complex numbers, ragged nested lists | `TypeError` |
| Non-integer `num_bits` (e.g. `8.0`, `"8"`, `True`) | `TypeError` |
| Non-integer levels passed to `dequantize_gradients` | `TypeError` |

### Testing

```bash
python -m pytest module2_privacy/tests/test_optimization.py -v
```

Result: 106 passed. The full Module 2 suite (`python -m pytest module2_privacy/tests`) gives 175 passed.

### Demo

```bash
python module2_privacy/optimization.py
```

On a synthetic 4x5 gradient (seed 0), the actual output includes:
```text
8-bit quantization: dtype=int8, scale=0.001831, max error=0.000887 (bound scale/2=0.000915)
4-bit quantization: dtype=int8, scale=0.033215, max error=0.013210 (bound scale/2=0.016607)
2-bit quantization: dtype=int8, scale=0.232503, max error=0.107912 (bound scale/2=0.116252)
Top-K sparsification (sparsity 0.75): kept 5 of 20 values, shape (4, 5)
```

### Usage

```python
from optimization import quantize_gradients, dequantize_gradients, top_k_sparsify

sparse, mask = top_k_sparsify(gradients, sparsity_ratio=0.9)  # keep top 10%
levels, scale = quantize_gradients(sparse, num_bits=8)         # send levels + scale
restored = dequantize_gradients(levels, scale)                 # receiver side
```

Note: these are lossy compressions. Quantized integer levels are not directly
compatible with CKKS encryption, so dequantize before calling `encrypt_model_weights`.
The client-side ordering of DP, compression and encryption is implemented in `privacy_pipeline.py` (see below).

## Privacy Pipeline (`privacy_pipeline.py`)

### Architecture

```text
 CLIENT (holds raw update + secret key)                          SERVER (public context only)
 ┌──────────────────────────────────────────────────────────┐
 │ raw update (any shape)                                   │
 │   1. validate     optimization._validate_gradients       │
 │   2. L2 clip      differential_privacy (max_norm)        │
 │   3. Gauss noise  differential_privacy.add_gaussian_noise│
 │   4. quantize     optimization.quantize_gradients        │
 │      dequantize   optimization.dequantize_gradients      │
 │   5. Top-K        optimization.top_k_sparsify            │
 │   6. CKKS input   dense flat list -> encrypt_model_weights ──► encrypted_fedavg ──► key holder
 │                                                          │    (fhe_aggregation)    decrypts
 │   residual (noisy - sent) kept locally                   │                         aggregate
 └──────────────────────────────────────────────────────────┘
```

The pipeline re-implements nothing. Each stage calls the existing Module 2
function, and the pipeline only connects them and records what each did.

### Component execution order
| # | Stage | Function reused | Output |
|---|---|---|---|
| 1 | Validate | `optimization._validate_gradients` | float64 array, shape kept |
| 2 | Clip (L2 ≤ `max_norm`) | `differential_privacy.add_gaussian_noise` (clips internally) or `clip_gradients` when noise is off | clipped array |
| 3 | Gaussian noise | `differential_privacy.add_gaussian_noise` | noisy array, `noise_std` |
| 4 | Quantize, then dequantize | `optimization.quantize_gradients` / `dequantize_gradients` | int levels + scale, then floats |
| 5 | Top-K sparsify | `optimization.top_k_sparsify` | dense array with zeros + mask |
| 6 | Prepare for CKKS | `PipelineResult.to_ckks_input()` → `encryption.encrypt_model_weights` (`encrypt_result`) | flat list of Python floats |

Stages 2–5 can be configured or turned off: `add_noise=False`, `num_bits=None` or `sparsity_ratio=None`.

### Numerical compatibility between stages
- **Quantization → CKKS:** each client has its own `scale`, so integer levels from
  different clients are not comparable. Averaging raw levels would be wrong; a test
  shows two clients with identical levels but different scales. The pipeline
  therefore **dequantizes** (`level * scale`) before encryption.
- **Quantization → Top-K:** Top-K runs on the dequantized values, so every kept
  value is exactly `level * scale`. Values with the same level are tied, and ties
  are broken by position.
- **Sparse → CKKS:** encrypted FedAvg adds vectors position by position, so all
  clients must send equal-length, aligned vectors. The CKKS input is the
  **dense** flattened update with zeros at dropped positions. Sparsity does
  **not** shrink the ciphertext.
- **Shape:** `PipelineResult.update` and `.residual` keep the input shape. The CKKS
  input is the row-major (`ravel`) flattening, so reshape the decrypted aggregate
  with `result.shape`.

### Sparse representation (plaintext transport)
`PipelineResult.to_sparse_payload()` returns:
```text
{"shape": tuple, "indices": uint32 flat indices (sorted) or None = all positions,
 "values": int levels (if quantized) or float64, "scale": float or None, "num_bits": int or None}
```
`sparse_payload_to_dense(payload)` rebuilds the exact dense update. Payload size
is `indices.nbytes + values.nbytes + 8` (scale). For example, 1,000 values at 8 bits and 90%
sparsity take 100×4 + 100×1 + 8 = 508 bytes, against 8,000 bytes as float64.
This format is for unencrypted transport and storage only. It cannot be
aggregated under CKKS without first being expanded to dense.

### Nothing is discarded silently
`PipelineResult.residual = noisy_update - sent_update` holds the dropped values
and the quantization error, so `sent + residual == noisy update` exactly (tested). It is
computed from the **noisy** update, so keeping it locally for error feedback does not
re-expose the pre-noise update. The result also records `original_norm`,
`was_clipped`, `noise_std`, `num_kept` and `num_elements`.

### Privacy statement
- Noise uses the existing classical Gaussian-mechanism calibration,
  `sigma = max_norm * sqrt(2 ln(1.25/delta)) / epsilon`, for **one release of one update**.
- There is **no privacy accounting** across rounds, clients or repeated releases.
- The classical calibration is only proven for `epsilon < 1`. `PipelineConfig` raises a
  `UserWarning` for `epsilon >= 1`.
- **This pipeline does not claim a formal differential privacy guarantee.**
- Quantization, sparsification and encryption come after the noise, so they don't
  weaken whatever guarantee the noise step provides (post-processing). They also
  add no privacy of their own.

### Usage
```python
from privacy_pipeline import PipelineConfig, process_client_updates, encrypt_result
from encryption import create_encryption_context
from fhe_aggregation import encrypted_fedavg

config = PipelineConfig(max_norm=1.0, epsilon=0.5, delta=1e-5, num_bits=8, sparsity_ratio=0.9)
results = process_client_updates(client_updates, config, rng=42)   # seeded, reproducible
ctx = create_encryption_context()
encrypted = [encrypt_result(ctx, r) for r in results]
aggregate = encrypted_fedavg(encrypted, sample_counts)
```
Demo: `python module2_privacy/privacy_pipeline.py`. With 3 clients and 4×5 updates,
encrypted and plaintext aggregates match within about 7e-06.

### Integration test results
`python -m pytest module2_privacy/tests/test_privacy_pipeline.py -v` → **73 passed**. Coverage:
- complete pipeline execution, including hand-checked clip → quantize → Top-K values
- output shape for 1-D to 4-D tensors
- finite outputs, and CKKS input made of plain Python floats
- sparse payload round trips for every stage combination, and payload size
- reproducible noise (same seed or generator gives identical output; different seeds differ)
- independent noise per client
- noise standard deviation matching `noise_std`
- compatibility with `encrypt_model_weights` / `decrypt_model_weights`, and with
  `encrypted_fedavg` on a public-context server
- input sizes 1 to 20,000, including inputs longer than one ciphertext
- invalid updates, configs, random generators and client lists

Full suite: **250 passed** (no regressions in the 175 earlier tests).

## Performance Evaluation (`benchmark_pipeline.py`)

### How to reproduce
```bash
python module2_privacy/benchmark_pipeline.py --output module2_privacy/benchmark_results.json
```
- Simulated client updates: `normal(0, 0.01)`, 5 clients per size, fixed seeds.
- Settings: `epsilon=0.5`, `delta=1e-5`, `max_norm=1.0`, 8-bit quantization, sparsity 0.9.
- Each timing is the median of 5 runs after 1 warm-up, per client update.
  "FedAvg all" is one aggregation over all 5 clients.
- "Baseline" = validate + clip + noise. "Optimized" = baseline + quantization + Top-K.
- Raw results are saved in [`benchmark_results.json`](benchmark_results.json).
- TenSEAL prints a notice that some operations are disabled for inputs longer than 4096 values.
  This doesn't affect encryption or FedAvg.

### Test setup
| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 5600H (6 cores / 12 threads) |
| RAM | 7.3 GB usable |
| OS | Windows 11 Home Single Language (10.0.26200) |
| Python / NumPy / TenSEAL | 3.12.0 / 1.26.4 / 0.3.18 |
| CKKS | `poly_modulus_degree=8192`, `coeff_mod_bit_sizes=[60,40,40,60]`, scale 2^40 |

Run on a laptop in single-process mode, with no CPU pinning and other applications open.
Run-to-run variation was not measured (one run of 5 repeats per size). Use the numbers to compare orders of magnitude, not exact values.

### Results (actual run, 2026-12-25)
| Values per update | Baseline (ms) | Optimized (ms) | Quantize (ms) | Top-K (ms) | Encrypt (ms) | FedAvg 5 clients (ms) | float64 size | Compressed payload | CKKS ciphertext | Relative L2 error of compression |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.123 | 0.350 | 0.079 | 0.189 | 14.23 | 14.38 | 7.8 KB | 508 B | 323.8 KB | 0.754 |
| 10,000 | 0.618 | 2.312 | 0.137 | 1.831 | 48.43 | 36.62 | 78.1 KB | 4.9 KB | 970.6 KB | 0.748 |
| 100,000 | 7.925 | 25.431 | 1.982 | 22.512 | 396.69 | 285.43 | 781.2 KB | 48.8 KB | 7.9 MB | 0.749 |

### What the measurements show
- **Payload size:** 8-bit quantization with 90% Top-K cuts the plaintext payload
  about 16× compared with float64 (7.8 KB → 508 B for 1,000 values).
- **Processing time:** the optimization stages make client processing about 3× slower than the
  baseline. Top-K dominates because it sorts all values (`O(n log n)`). Quantization is cheap.
  Both are small next to encryption.
- **Encryption dominates cost:** CKKS encryption takes 16–41× longer than the whole optimized pipeline (14.2 ms vs 0.35 ms at 1,000 values; 397 ms vs 25 ms at 100,000).
- **Ciphertext size:** a serialized ciphertext is about 10–41× larger than the float64 update (41× at 1,000 values, 12× at 10,000, 10× at 100,000), and sparsity
  doesn't reduce it because the encrypted vector is dense. So under CKKS, compression currently
  saves **no** bandwidth. It only helps on unencrypted channels or for storage.
- **Information loss:** the relative L2 error (`‖residual‖ / ‖noisy update‖`) is about 0.75 at 90%
  sparsity. Most of the dropped energy is noise, because at these settings the noise is much
  larger than the signal (see limitations).

### Known limitations
- **No formal DP guarantee:** there is no privacy accounting, and the classical calibration only holds for `epsilon < 1`.
- **Local DP noise overwhelms the signal:** with `max_norm=1`, `epsilon=0.5` and `delta=1e-5`, the
  per-coordinate noise std is about 9.69, while a clipped update has total L2 norm ≤ 1. Model
  utility would be very poor. Adding the noise centrally, or across clients under
  secure aggregation (`sigma / n` per client), would be needed. This is a design decision.
- **Compression doesn't shrink CKKS traffic:** ciphertexts are dense and fixed-size per 4096 slots.
- **Top-K is chosen across the whole tensor:** small layers may lose all their entries
  in a flattened multi-layer update.
- **Top-K on noisy values** mostly selects large noise draws. The signal is not preferentially kept.
- **Residual not used yet:** error feedback is not implemented.
- **Benchmark scope:** one machine, simulated Gaussian updates, single process, no network
  transfer times, and no real model or accuracy measurement.

### Remaining Integration Tasks
- [ ] Agree the update format (shape and dtype per layer) with Module 1 (client training).
- [ ] Agree the transport and serialization format, and the public-context distribution, with Module 3.
- [ ] Decide between local and central/distributed DP, and add privacy accounting (e.g. RDP).
- [ ] Error feedback using `PipelineResult.residual`.
- [ ] Per-layer Top-K, and a faster selection (`argpartition`) for large updates.
- [ ] Measure model accuracy with the pipeline on a real FL task.
- [ ] Benchmark serialization and network transfer, and larger CKKS parameters if needed.

## FHE Key Management (`key_management.py`)

> **Status: prototype.** These checks enforce the protocol against configuration mistakes
> and against a server that follows the protocol but tries to learn more. They are **not**
> cryptographic protection against a malicious server and have not had a security review.
> See [Key management limitations](#key-management-limitations).

### Intended architecture
1. Clients encrypt updates with the shared **public** CKKS context.
2. The aggregation server (Module 3) receives the encrypted updates.
3. The server validates the permitted metadata and context and ciphertext compatibility.
4. The server aggregates with `encrypted_fedavg` **without decrypting** any update. It holds
   only the public context, and `aggregate_updates` refuses to run with a context that contains a secret key.
5. Only the authorized decryptor (`KeyAuthority`) can decrypt, and only **aggregates**.
   Individual client updates are never decrypted.

```text
            ┌──────────────────────────────────────────┐
            │ KeyAuthority (authorized decryptor)      │  holds the SECRET key
            │ decrypt_aggregate(): aggregates only,    │  never sends it anywhere
            │ >= min_clients, once per round           │
            └──────┬──────────────────────────▲────────┘
  public context   │                          │ "aggregate" envelope
  + fingerprint    │                          │ (still encrypted)
 (trusted channel) ▼                          │
  ┌──────────────────────┐  "update"   ┌──────┴───────────────────────────┐
  │ Clients (Module 1)   │  envelopes  │ Aggregation server (Module 3)    │
  │ public context only  │ ──────────► │ public context only              │
  │ encrypt + seal_update│             │ aggregate_updates(): validate    │
  │ cannot decrypt       │             │ metadata + compatibility, then   │
  └──────────────────────┘             │ encrypted_fedavg; cannot decrypt │
                                       └──────────────────────────────────┘
```

### Public and secret key responsibilities
| Role | Holds | Can | Cannot |
|---|---|---|---|
| Key authority (`KeyAuthority`) | private context (secret key) | create keys, export the public context, decrypt **aggregate** envelopes that pass its policy, store its key encrypted | decrypt individual update envelopes (refused); decrypt the same round twice (refused) |
| Client | public context | encrypt and `seal_update` its own update | decrypt anything (no secret key) |
| Aggregation server | public context | `aggregate_updates`: validate and aggregate encrypted updates | decrypt anything; run with a secret-key context (refused) |

### Why contexts need explicit checks
In TenSEAL, contexts are **not interchangeable**. If you load a ciphertext into a different
context with the same parameters, it raises **no error** and decrypts to garbage (about 1e31).
This was verified on TenSEAL 0.3.18, and `test_raw_tenseal_silently_decrypts_garbage_under_wrong_key`
records it. Every check therefore uses both a key **fingerprint** and the **parameters**:

| Check | Function | Rejects with |
|---|---|---|
| Same key | `context_fingerprint` (SHA-256 of the public key), checked in every envelope | `KeyMismatchError` |
| Same CKKS parameters (scheme, polynomial degree, total modulus bits, levels, global scale) | `context_parameters`, `check_context_compatibility`, `load_public_context(expected_parameters=...)` | `IncompatibleContextError` |
| Fresh, compatible ciphertext (top data level, context scale, 2 polynomials, not transparent, same degree) | `check_ciphertext_compatibility` (in `seal_update` and on the server) | `IncompatibleContextError` |

### Envelope format and permitted metadata
`b"M2EV1"` + 32-byte key fingerprint + 4-byte header length + JSON header + CKKS ciphertext.
Only these header fields are allowed, and unknown or missing fields are rejected:

| Envelope | Fields |
|---|---|
| `update` (client → server) | `kind`, `client_id` (1–64 chars `[A-Za-z0-9_.-]`), `round_id` (int ≥ 0), `num_samples` (int > 0), `length` |
| `aggregate` (server → authority) | `kind`, `round_id`, `num_clients`, `client_ids`, `sample_counts`, `contributors` (SHA-256 of each client envelope), `length` |

The header is **plaintext and unsigned**. It must not contain sensitive data.

### Server-side validation (`aggregate_updates`)
1. The context is public (`SecretKeyExposureError` if it has a secret key), is usable CKKS,
   and matches `expected_fingerprint` if given.
2. There are at least `min_clients` envelopes (default 2).
3. For each envelope:
   - `kind == "update"` and only permitted metadata
   - the same key fingerprint as the server context
   - a matching `round_id`
   - a unique `client_id`
   - not a replayed (byte-identical) envelope
   - its length matches its metadata and the other clients
   - the ciphertext loads and passes `check_ciphertext_compatibility`
4. `encrypted_fedavg(vectors, num_samples)` runs, and the result is returned as an `aggregate` envelope. Nothing is decrypted.

### Authorized decryption (`KeyAuthority.decrypt_aggregate`)
It decrypts only if all of these hold:
- the envelope kind is `aggregate`; an individual update raises `UnauthorizedDecryptionError`
- the envelope is under the authority's own key
- the metadata is consistent: counts match, no duplicate clients or contributors
- `num_clients >= min_clients` (default 2, minimum 2). This is enforced even if the server was configured with `min_clients=1`.
- optionally, no client's share of the samples exceeds `max_client_weight_share`
- the round matches `expected_round_id`, if given
- the round has not been decrypted before. This blocks differencing, where aggregate(A,B,C) minus aggregate(B,C) would reveal A.

There is **no** generic `decrypt` method on `KeyAuthority`.

### Serialization workflow
1. **Key authority:** `authority = KeyAuthority()`, then `fp = authority.save_public_context("public.ctx")`.
   Publish `fp` over a trusted channel.
2. **Clients and server:** `ctx = load_public_context_file("public.ctx", expected_fingerprint=fp, expected_parameters={...})`.
   This refuses corrupted, non-CKKS, secret-key-bearing, wrong-key or wrong-parameter contexts.
3. **Client:** `env = seal_update(encrypt_result(ctx, pipeline_result), client_id, round_id, num_samples)`.
4. **Server:** `agg = aggregate_updates(envelopes, ctx, round_id, expected_fingerprint=fp)`.
5. **Key authority:** `values = authority.decrypt_aggregate(agg, expected_round_id=round_id)`.
6. **Optional key persistence:** `authority.save("/outside/repo/authority.m2sk", passphrase)`, using scrypt and AES-256-GCM.
   The passphrase comes from a prompt, OS keystore or secret manager, never from code or config.
   `.m2sk` files are refused inside a git working tree and are listed in `.gitignore`.

The public context holds only the public key by default (464,855 bytes in the demo run).
Galois keys (about 33 MB) and relinearization keys are left out because FedAvg doesn't need them.

The demo is `python module2_privacy/key_management.py`. In the actual run, 3 clients were aggregated by a
public-context server, the decrypted aggregate `[0.55, 0.650001, 0.750001]` matched the expected
`[0.55, 0.65, 0.75]`, and these were refused: decrypting an individual update
(`UnauthorizedDecryptionError`), decrypting the same round twice (`UnauthorizedDecryptionError`),
and server aggregation with a private context (`SecretKeyExposureError`).

### Errors
| Situation | Error |
|---|---|
| Missing, wrong-type, corrupted or truncated context; BFV or unscaled CKKS context | `InvalidContextError` |
| Different CKKS parameters or scale; non-fresh, transparent or incompatible ciphertext | `IncompatibleContextError` |
| Different key (fingerprint mismatch) | `KeyMismatchError` |
| Secret key in a "public" context, a private context given to the server, or a secret file inside a git repo | `SecretKeyExposureError` |
| Malformed or corrupted envelope or ciphertext, wrong passphrase, tampered secret file | `InvalidPayloadError` |
| Unknown, missing or invalid metadata; wrong round; duplicate client or replay; length mismatch; too few clients at the server | `MetadataError` (subclass of `InvalidPayloadError`) |
| Decrypting an individual update, too few clients, weight share too high, wrong round, or round already decrypted | `UnauthorizedDecryptionError` |

### Tests (`tests/test_key_management.py`, 111 passed)
- public/secret separation, export and load, file round trip
- invalid contexts: missing, corrupted, BFV, no scale, secret-key-bearing, wrong fingerprint, wrong parameters
- incompatible contexts and non-fresh ciphertexts
- permitted metadata, including rejecting extra fields
- server aggregation with a public context; the server refuses a private context and cannot decrypt client updates or the aggregate
- server rejection of wrong key, wrong round, duplicate client, replay, length mismatch, corrupted ciphertext and too few clients
- unauthorized decryption: individual update, second decryption of a round, single-client aggregate, weight cap, wrong key, inconsistent metadata
- the full privacy-pipeline workflow
- secret-key storage: encrypted, randomized, wrong passphrase, tampering, git-repo refusal
- regression of the existing encryption and aggregation functions

### Key management limitations
- **Not cryptographically enforced against a malicious server.** Envelope metadata is not
  signed. A malicious server can relabel one client's ciphertext as an "aggregate" of fake
  clients, and the authority will decrypt it. `test_limitation_forged_aggregate_metadata_is_not_detected`
  demonstrates this. Fixing it requires authenticated clients (signatures) plus verifiable
  aggregation, or **threshold or multi-key decryption** so that no single party can decrypt alone.
- **Sybil and weighting attacks.** Without client authentication, a server can add fake
  clients (e.g. encrypted zeros) or skew sample counts to isolate one client.
  `max_client_weight_share` limits the skew only when the reported counts are honest.
- **The single key authority is fully trusted.** If it receives an individual ciphertext by
  another route, it holds the key and could decrypt it outside this API.
- **Round tracking is in memory only.** It is lost when the authority restarts, so it needs persistent storage.
- **Python is not a secure enclave.** The name-mangled attribute, the `repr` guard and the pickle refusal
  prevent accidental exposure only. Key material can't be reliably wiped from memory.
- **No key rotation, revocation or expiry.**
- **No transport security.** TLS and message authentication are out of scope for Module 2.
- **Passphrase protection** checks only length. Production use needs a KMS, HSM or OS keystore.
  On Windows, `chmod 0o600` has limited effect.
- **Parameters:** the CKKS parameters (`poly_modulus_degree=8192`, 200-bit modulus, scale 2^40)
  are the existing Module 2 choice and have not been independently reviewed for a target security level.
- **No formal privacy guarantee.** Encryption hides individual updates from the server, but the
  decrypted aggregate is visible to the authority. The DP noise has no privacy accounting (see the Privacy Pipeline section).

### Remaining integration requirements
- [ ] Decide who operates the `KeyAuthority`. It must not be the aggregation server.
- [ ] Choose the trusted channel for the public context and fingerprint, with Module 3.
- [ ] Have Module 1 clients produce `seal_update` envelopes, and the Module 3 server call `aggregate_updates`.
- [ ] Add client authentication and signed envelopes. Then the authority can verify contributors.
- [ ] Evaluate threshold or multi-key CKKS (not supported by TenSEAL) to remove the single trusted decryptor.
- [ ] Store the authority's decrypted-round log persistently, and define key rotation.
- [ ] Integrate with a production secret store, and have the parameters and design security-reviewed.
