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
| Unit tests | `tests/` | 63 tests, all passing locally |
| Differential privacy | `differential_privacy.py` | Not started (empty file) |
| Gradient quantization / sparsification | `optimization.py` | Not started (empty file) |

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
  aggregate* can still leak information. Differential privacy (planned) addresses this.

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

Latest local result: `63 passed`.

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
- [ ] Differential privacy (`differential_privacy.py`): gradient clipping and Gaussian/Laplace noise.
- [ ] Gradient quantization and sparsification (`optimization.py`).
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
