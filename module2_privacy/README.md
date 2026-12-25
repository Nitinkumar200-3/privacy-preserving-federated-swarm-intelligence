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
| Unit tests | `tests/` | 175 tests, all passing locally |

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

Latest local result (all Module 2 tests): `175 passed`
(encryption 29, aggregation 34, differential privacy 6, optimization 106).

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
- [ ] Decide how compression combines with CKKS encryption and DP in the client pipeline.
- [ ] Key management: distributing the public context and keeping the secret key off the server.
- [ ] Check that all client updates share the same encryption context
      (currently the caller's responsibility).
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
How compression, DP and encryption are ordered in the client pipeline is still to be decided.
