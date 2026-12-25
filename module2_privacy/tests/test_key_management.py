"""Tests for FHE key management (key_management.py).

All keys are generated during the test session and all files go to
pytest's temporary directories. TEST_PASSPHRASE is a test value, not a secret.
"""

import json
import pickle
import struct

import numpy as np
import pytest
import tenseal as ts

from encryption import (
    create_encryption_context,
    decrypt_model_weights,
    encrypt_model_weights,
)
from fhe_aggregation import encrypted_fedavg
from key_management import (
    ENVELOPE_MAGIC,
    IncompatibleContextError,
    InvalidContextError,
    InvalidPayloadError,
    KeyAuthority,
    KeyManagementError,
    KeyMismatchError,
    MetadataError,
    SecretKeyExposureError,
    UnauthorizedDecryptionError,
    _build_envelope,
    aggregate_updates,
    check_ciphertext_compatibility,
    check_context_compatibility,
    context_fingerprint,
    context_parameters,
    export_public_context,
    export_secret_context,
    import_secret_context,
    load_public_context,
    load_public_context_file,
    load_secret_context,
    read_envelope,
    save_public_context,
    save_secret_context,
    seal_update,
)
from privacy_pipeline import PipelineConfig, encrypt_result, process_client_updates

TEST_PASSPHRASE = "test-only-passphrase-not-a-secret"
ATOL = 1e-4
PROJECT_PARAMS = {"scheme": "SCHEME_TYPE.CKKS", "poly_modulus_degree": 8192,
                  "coeff_modulus_bits": 200, "levels": 2, "global_scale": 2.0 ** 40}


@pytest.fixture
def authority(context):
    """Fresh authority per test (it remembers decrypted rounds)."""
    return KeyAuthority(context)


@pytest.fixture(scope="module")
def public_bytes(context):
    return export_public_context(context)


@pytest.fixture(scope="module")
def client_context(public_bytes, context):
    return load_public_context(public_bytes, context_fingerprint(context))


@pytest.fixture(scope="module")
def server_context(public_bytes, context):
    return load_public_context(public_bytes, context_fingerprint(context))


@pytest.fixture(scope="module")
def other_context():
    """An independently generated key with the same parameters."""
    return create_encryption_context()


def make_envelopes(ctx, updates, counts=None, round_id=1, prefix="client"):
    counts = counts or [100] * len(updates)
    return [seal_update(encrypt_model_weights(ctx, u), f"{prefix}-{i}", round_id, n)
            for i, (u, n) in enumerate(zip(updates, counts))]


def rewrite_header(envelope, **changes):
    """Re-pack an envelope with modified metadata (simulates tampering)."""
    parsed = read_envelope(envelope)
    meta = dict(parsed["metadata"], **changes)
    header = json.dumps(meta, sort_keys=True).encode()
    return (ENVELOPE_MAGIC + bytes.fromhex(parsed["fingerprint"])
            + struct.pack(">I", len(header)) + header + parsed["ciphertext"])


UPDATES = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
COUNTS = [100, 300, 600]


# ---- public / secret context separation ----------------------------------

def test_export_public_context_has_no_secret_key(public_bytes):
    loaded = ts.context_from(public_bytes)
    assert not loaded.has_secret_key()
    assert loaded.has_public_key() and loaded.is_public()


def test_export_omits_optional_keys_by_default(public_bytes):
    loaded = ts.context_from(public_bytes)
    assert not loaded.has_galois_keys() and not loaded.has_relin_keys()


def test_export_can_include_optional_keys(context):
    data = export_public_context(context, include_galois_keys=True,
                                 include_relin_keys=True)
    loaded = load_public_context(data)
    assert loaded.has_galois_keys() and loaded.has_relin_keys()
    assert not loaded.has_secret_key()


def test_export_rejects_missing_optional_keys(client_context):
    with pytest.raises(InvalidContextError):
        export_public_context(client_context, include_galois_keys=True)


@pytest.mark.parametrize("bad", [None, b"bytes", "context", 42])
def test_export_rejects_non_context(bad):
    with pytest.raises(InvalidContextError):
        export_public_context(bad)


def test_load_public_context(public_bytes, context):
    ctx = load_public_context(public_bytes, context_fingerprint(context).upper(),
                              expected_parameters=PROJECT_PARAMS)
    assert not ctx.has_secret_key()
    assert context_parameters(ctx) == PROJECT_PARAMS


def test_fingerprint_shared_by_private_and_public_copies(context, client_context):
    copy = context.copy()
    copy.make_context_public()
    fp = context_fingerprint(context)
    assert context_fingerprint(copy) == fp == context_fingerprint(client_context)
    assert len(fp) == 64


def test_public_context_file_roundtrip(tmp_path, authority):
    path = tmp_path / "public.ctx"
    fp = authority.save_public_context(str(path))
    ctx = load_public_context_file(str(path), expected_fingerprint=fp)
    assert not ctx.has_secret_key()
    with pytest.raises(FileExistsError):
        authority.save_public_context(str(path))
    authority.save_public_context(str(path), overwrite=True)
    assert [p.name for p in tmp_path.iterdir()] == ["public.ctx"]


def test_missing_public_context_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_public_context_file(str(tmp_path / "missing.ctx"))


# ---- invalid and incompatible contexts -----------------------------------

@pytest.mark.parametrize("bad", [None, b"", "", "text", 123, [1, 2]])
def test_load_rejects_missing_or_wrong_type(bad):
    with pytest.raises(InvalidContextError):
        load_public_context(bad)


def test_load_rejects_corrupted_data(public_bytes):
    for bad in (b"garbage", public_bytes[:100], public_bytes[:-10],
                np.random.default_rng(0).bytes(2048)):
        with pytest.raises(InvalidContextError):
            load_public_context(bad)


def test_load_rejects_bfv_context():
    bfv = ts.context(ts.SCHEME_TYPE.BFV, poly_modulus_degree=4096, plain_modulus=1032193)
    with pytest.raises(InvalidContextError, match="CKKS"):
        load_public_context(bfv.serialize(save_secret_key=False))


def test_load_rejects_ckks_context_without_scale():
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60, 40, 40, 60])
    with pytest.raises(InvalidContextError):
        load_public_context(ctx.serialize(save_secret_key=False))


def test_load_rejects_context_with_secret_key(context):
    with pytest.raises(SecretKeyExposureError):
        load_public_context(context.serialize(save_secret_key=True))


def test_load_rejects_unexpected_fingerprint(public_bytes, other_context):
    with pytest.raises(KeyMismatchError):
        load_public_context(public_bytes, context_fingerprint(other_context))


def test_load_rejects_unexpected_parameters(public_bytes):
    with pytest.raises(IncompatibleContextError):
        load_public_context(public_bytes, expected_parameters={"poly_modulus_degree": 16384})
    with pytest.raises(ValueError):
        load_public_context(public_bytes, expected_parameters={"no_such_param": 1})


def test_context_compatibility_same_key(context, client_context):
    check_context_compatibility(client_context, context)


def test_context_compatibility_other_key(context, other_context):
    with pytest.raises(KeyMismatchError):
        check_context_compatibility(other_context, context)


def test_context_compatibility_other_parameters(context):
    big = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=16384,
                     coeff_mod_bit_sizes=[60, 40, 40, 40, 60])
    big.global_scale = 2 ** 40
    with pytest.raises(IncompatibleContextError):
        check_context_compatibility(big, context)
    other_scale = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                             coeff_mod_bit_sizes=[60, 40, 40, 60])
    other_scale.global_scale = 2 ** 30
    with pytest.raises(IncompatibleContextError):
        check_context_compatibility(other_scale, context)


def test_raw_tenseal_silently_decrypts_garbage_under_wrong_key(context, other_context):
    """Documents the TenSEAL behaviour the fingerprint checks guard against."""
    raw = encrypt_model_weights(context, [1.0, 2.0]).serialize()
    garbage = ts.ckks_vector_from(other_context, raw).decrypt()
    assert not np.allclose(garbage, [1.0, 2.0], atol=1.0)


def test_ciphertext_compatibility_fresh_ok(client_context):
    check_ciphertext_compatibility(encrypt_model_weights(client_context, [1.0]), client_context)


def test_ciphertext_compatibility_rejects_non_fresh(client_context):
    used = encrypt_model_weights(client_context, [1.0]) * 2.0  # consumes a level
    with pytest.raises(IncompatibleContextError, match="level"):
        check_ciphertext_compatibility(used, client_context)
    with pytest.raises(IncompatibleContextError):
        seal_update(used, "c", 1, 10)


# ---- envelopes and permitted metadata ------------------------------------

def test_seal_update_metadata(client_context, context):
    env = seal_update(encrypt_model_weights(client_context, [1.0, 2.0]), "client-7", 3, 42)
    parsed = read_envelope(env)
    assert parsed["metadata"] == {"kind": "update", "client_id": "client-7",
                                  "round_id": 3, "num_samples": 42, "length": 2}
    assert parsed["fingerprint"] == context_fingerprint(context)


@pytest.mark.parametrize("client_id, round_id, num_samples", [
    ("", 1, 10), ("has space", 1, 10), ("x" * 65, 1, 10), (7, 1, 10),
    ("c", -1, 10), ("c", 1.0, 10), ("c", True, 10),
    ("c", 1, 0), ("c", 1, -5), ("c", 1, 2.5), ("c", 1, None),
])
def test_seal_update_rejects_invalid_metadata(client_context, client_id, round_id, num_samples):
    with pytest.raises(MetadataError):
        seal_update(encrypt_model_weights(client_context, [1.0]), client_id, round_id, num_samples)


def test_seal_update_rejects_non_vector():
    with pytest.raises(InvalidPayloadError):
        seal_update([1.0, 2.0], "c", 1, 10)


@pytest.mark.parametrize("bad", [None, "text", b"", b"M2EV1", b"XXXXX" + b"\0" * 64])
def test_read_envelope_rejects_malformed(bad):
    with pytest.raises(InvalidPayloadError):
        read_envelope(bad)


def test_read_envelope_rejects_extra_metadata_field(client_context):
    env = make_envelopes(client_context, [[1.0]])[0]
    with pytest.raises(MetadataError, match="not permitted"):
        read_envelope(rewrite_header(env, email="someone@example.com"))


def test_read_envelope_rejects_bad_header(client_context):
    env = make_envelopes(client_context, [[1.0]])[0]
    fixed = len(ENVELOPE_MAGIC) + 32
    with pytest.raises(InvalidPayloadError):
        read_envelope(env[:fixed] + struct.pack(">I", 10 ** 9) + env[fixed + 4:])
    broken = env[:fixed + 4] + b"\xff" + env[fixed + 5:]  # header no longer valid UTF-8/JSON
    with pytest.raises(MetadataError):
        read_envelope(broken)


# ---- server-side aggregation: no secret key, no decryption ---------------

def test_server_aggregates_without_secret_key(authority, client_context, server_context):
    envelopes = make_envelopes(client_context, UPDATES, COUNTS)
    aggregate = aggregate_updates(envelopes, server_context, round_id=1,
                                  expected_fingerprint=authority.fingerprint)
    meta = read_envelope(aggregate)["metadata"]
    assert meta["kind"] == "aggregate"
    assert meta["num_clients"] == 3 and meta["sample_counts"] == COUNTS
    assert not server_context.has_secret_key()
    np.testing.assert_allclose(
        authority.decrypt_aggregate(aggregate, expected_round_id=1),
        np.average(UPDATES, axis=0, weights=COUNTS), atol=ATOL,
    )


def test_server_refuses_private_context(client_context, context):
    envelopes = make_envelopes(client_context, UPDATES)
    with pytest.raises(SecretKeyExposureError):
        aggregate_updates(envelopes, context, round_id=1)


def test_server_cannot_decrypt_client_updates(client_context, server_context):
    envelope = make_envelopes(client_context, [[1.0, 2.0]])[0]
    vector = ts.ckks_vector_from(server_context, read_envelope(envelope)["ciphertext"])
    with pytest.raises(ValueError, match="secret key"):
        decrypt_model_weights(server_context, vector)
    with pytest.raises(ValueError):
        vector.decrypt()


def test_server_cannot_decrypt_aggregate(client_context, server_context):
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES), server_context, 1)
    vector = ts.ckks_vector_from(server_context, read_envelope(aggregate)["ciphertext"])
    with pytest.raises(ValueError):
        vector.decrypt()


def test_server_rejects_too_few_clients(client_context, server_context):
    with pytest.raises(MetadataError, match="at least 2"):
        aggregate_updates(make_envelopes(client_context, UPDATES[:1]), server_context, 1)
    with pytest.raises(MetadataError):
        aggregate_updates(make_envelopes(client_context, UPDATES), server_context, 1,
                          min_clients=5)


def test_server_rejects_other_key(client_context, server_context, other_context):
    mixed = make_envelopes(client_context, UPDATES[:2]) + \
        make_envelopes(other_context, UPDATES[2:], prefix="other")
    with pytest.raises(KeyMismatchError):
        aggregate_updates(mixed, server_context, 1)


def test_server_checks_expected_fingerprint(client_context, server_context, other_context):
    with pytest.raises(KeyMismatchError):
        aggregate_updates(make_envelopes(client_context, UPDATES), server_context, 1,
                          expected_fingerprint=context_fingerprint(other_context))


def test_server_rejects_wrong_round(client_context, server_context):
    envelopes = make_envelopes(client_context, UPDATES[:2]) + \
        make_envelopes(client_context, UPDATES[2:], round_id=2, prefix="late")
    with pytest.raises(MetadataError, match="round"):
        aggregate_updates(envelopes, server_context, round_id=1)


def test_server_rejects_duplicate_client_and_replay(client_context, server_context):
    envelopes = make_envelopes(client_context, UPDATES)
    with pytest.raises(MetadataError, match="Duplicate client_id"):
        aggregate_updates(envelopes + make_envelopes(client_context, [[1.0, 1.0, 1.0]]),
                          server_context, 1)
    with pytest.raises(MetadataError):
        aggregate_updates([envelopes[0], envelopes[0], envelopes[1]], server_context, 1)


def test_server_rejects_length_mismatch(client_context, server_context):
    envelopes = make_envelopes(client_context, [[1.0, 2.0], [1.0, 2.0, 3.0]])
    with pytest.raises(MetadataError):
        aggregate_updates(envelopes, server_context, 1)
    lying = rewrite_header(envelopes[0], length=3)
    with pytest.raises(MetadataError, match="metadata says"):
        aggregate_updates([lying, envelopes[1]], server_context, 1)


def test_server_rejects_update_envelope_kind_only(client_context, server_context):
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES), server_context, 1)
    with pytest.raises(MetadataError, match="not a client update"):
        aggregate_updates([aggregate] + make_envelopes(client_context, UPDATES[:1]),
                          server_context, 1)


def test_server_rejects_corrupted_ciphertext(client_context, server_context):
    envelopes = make_envelopes(client_context, UPDATES)
    parsed = read_envelope(envelopes[0])
    header = json.dumps(parsed["metadata"], sort_keys=True).encode()
    corrupted = (ENVELOPE_MAGIC + bytes.fromhex(parsed["fingerprint"])
                 + struct.pack(">I", len(header)) + header + b"\x00" * 200)
    with pytest.raises(InvalidPayloadError):
        aggregate_updates([corrupted] + envelopes[1:], server_context, 1)


@pytest.mark.parametrize("kwargs, error", [
    (dict(round_id=-1), ValueError), (dict(round_id=1, min_clients=0), ValueError),
])
def test_server_rejects_invalid_arguments(client_context, server_context, kwargs, error):
    with pytest.raises(error):
        aggregate_updates(make_envelopes(client_context, UPDATES), server_context, **kwargs)


@pytest.mark.parametrize("bad", [None, b"envelope", "text"])
def test_server_rejects_non_list(server_context, bad):
    with pytest.raises(TypeError):
        aggregate_updates(bad, server_context, 1)


# ---- authorized decryption only ------------------------------------------

def test_authority_refuses_individual_update(authority, client_context):
    envelope = make_envelopes(client_context, [[1.0, 2.0]])[0]
    with pytest.raises(UnauthorizedDecryptionError, match="individual"):
        authority.decrypt_aggregate(envelope)


def test_authority_has_no_generic_decrypt(authority):
    assert not hasattr(authority, "decrypt")


def test_authority_refuses_round_already_decrypted(authority, client_context, server_context):
    """Blocks differencing two aggregates of the same round."""
    envs = make_envelopes(client_context, UPDATES)
    first = aggregate_updates(envs, server_context, 1)
    subset = aggregate_updates(envs[1:], server_context, 1)
    authority.decrypt_aggregate(first)
    with pytest.raises(UnauthorizedDecryptionError, match="already decrypted"):
        authority.decrypt_aggregate(subset)


def test_authority_refuses_wrong_round(authority, client_context, server_context):
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES), server_context, 1)
    with pytest.raises(UnauthorizedDecryptionError):
        authority.decrypt_aggregate(aggregate, expected_round_id=2)


def test_authority_min_clients_policy(context, client_context, server_context):
    strict = KeyAuthority(context, min_clients=4)
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES), server_context, 1)
    with pytest.raises(UnauthorizedDecryptionError, match="at least 4"):
        strict.decrypt_aggregate(aggregate)


def test_authority_refuses_single_client_aggregate(authority, client_context, server_context):
    """Even if the server is configured with min_clients=1."""
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES[:1]),
                                  server_context, 1, min_clients=1)
    with pytest.raises(UnauthorizedDecryptionError):
        authority.decrypt_aggregate(aggregate)


def test_authority_weight_share_policy(context, client_context, server_context):
    capped = KeyAuthority(context, max_client_weight_share=0.5)
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES, [10, 10, 980]),
                                  server_context, 1)
    with pytest.raises(UnauthorizedDecryptionError, match="weight"):
        capped.decrypt_aggregate(aggregate)


def test_authority_refuses_other_key(context, client_context, server_context, other_context):
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES), server_context, 1)
    with pytest.raises(KeyMismatchError):
        KeyAuthority(other_context).decrypt_aggregate(aggregate)


def test_authority_rejects_inconsistent_aggregate_metadata(authority, client_context,
                                                           server_context):
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES), server_context, 1)
    with pytest.raises(MetadataError):
        authority.decrypt_aggregate(rewrite_header(aggregate, num_clients=5))
    with pytest.raises(MetadataError):
        meta = read_envelope(aggregate)["metadata"]
        authority.decrypt_aggregate(rewrite_header(
            aggregate, client_ids=["a", "a", "b"]))
    assert meta["num_clients"] == 3


def test_limitation_forged_aggregate_metadata_is_not_detected(authority, client_context):
    """KNOWN LIMITATION (documented in the README): envelope metadata is not
    signed, so a malicious server can relabel one client's ciphertext as an
    'aggregate' of fake clients and the authority will decrypt it. Preventing
    this needs client signatures, verifiable aggregation or threshold decryption."""
    env = make_envelopes(client_context, [[0.42, -0.42]])[0]
    parsed = read_envelope(env)
    forged = _build_envelope(bytes.fromhex(parsed["fingerprint"]), {
        "kind": "aggregate", "round_id": 1, "num_clients": 2,
        "client_ids": ["fake-a", "fake-b"], "sample_counts": [1, 1],
        "contributors": ["a" * 64, "b" * 64], "length": 2,
    }, parsed["ciphertext"])
    np.testing.assert_allclose(authority.decrypt_aggregate(forged), [0.42, -0.42], atol=ATOL)


@pytest.mark.parametrize("kwargs", [dict(min_clients=1), dict(min_clients=2.0),
                                    dict(max_client_weight_share=0),
                                    dict(max_client_weight_share=1.5)])
def test_authority_rejects_invalid_policy(context, kwargs):
    with pytest.raises(ValueError):
        KeyAuthority(context, **kwargs)


def test_full_pipeline_workflow(authority, public_bytes):
    """Privacy pipeline -> client envelopes -> server aggregation -> authority."""
    client_ctx = load_public_context(public_bytes, authority.fingerprint,
                                     expected_parameters=PROJECT_PARAMS)
    server_ctx = load_public_context(public_bytes, authority.fingerprint,
                                     expected_parameters=PROJECT_PARAMS)
    rng = np.random.default_rng(0)
    updates = [rng.normal(0, 0.1, size=(4, 3)) for _ in range(3)]
    counts = [100, 200, 700]
    config = PipelineConfig(max_norm=1.0, epsilon=0.5, delta=1e-5,
                            num_bits=8, sparsity_ratio=0.5)
    results = process_client_updates(updates, config, rng=1)

    envelopes = [seal_update(encrypt_result(client_ctx, r), f"client-{i}", 7, n)
                 for i, (r, n) in enumerate(zip(results, counts))]
    aggregate = aggregate_updates(envelopes, server_ctx, 7, authority.fingerprint)
    decrypted = np.reshape(authority.decrypt_aggregate(aggregate, 7), (4, 3))
    expected = np.average([r.update for r in results], axis=0, weights=counts)
    np.testing.assert_allclose(decrypted, expected, atol=ATOL)


# ---- secret-key isolation and storage ------------------------------------

def test_key_authority_requires_private_context(client_context):
    with pytest.raises(InvalidContextError):
        KeyAuthority(client_context)
    with pytest.raises(InvalidContextError):
        KeyAuthority("not a context")


def test_key_authority_repr_and_pickle_do_not_leak(authority):
    assert repr(authority).startswith("KeyAuthority(fingerprint=")
    assert len(repr(authority)) < 80
    with pytest.raises(TypeError):
        pickle.dumps(authority)


def test_key_authority_exposes_no_context_attribute(authority):
    assert [a for a in vars(authority) if not a.startswith("_")] == []
    assert not any(isinstance(v, ts.Context) for k, v in vars(authority).items()
                   if not k.startswith("_KeyAuthority__"))


def test_aggregate_envelope_contains_no_secret_key(authority, client_context,
                                                   server_context, context):
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES), server_context, 1)
    secret_serialization = context.serialize(save_secret_key=True,
                                             save_galois_keys=False, save_relin_keys=False)
    assert secret_serialization[200:264] not in aggregate


def test_secret_blob_is_encrypted_and_randomized(context):
    blob = export_secret_context(context, TEST_PASSPHRASE)
    plain = context.serialize(save_secret_key=True, save_galois_keys=False,
                              save_relin_keys=False)
    assert plain[200:264] not in blob and plain[-64:] not in blob
    assert blob != export_secret_context(context, TEST_PASSPHRASE)


def test_secret_blob_roundtrip(context):
    blob = export_secret_context(context, TEST_PASSPHRASE)
    restored = import_secret_context(blob, TEST_PASSPHRASE, context_fingerprint(context))
    assert restored.has_secret_key()
    assert context_fingerprint(restored) == context_fingerprint(context)


def test_wrong_passphrase_rejected(context):
    blob = export_secret_context(context, TEST_PASSPHRASE)
    with pytest.raises(InvalidPayloadError, match="passphrase"):
        import_secret_context(blob, "a-different-passphrase")


@pytest.mark.parametrize("position", [3, 20, 60, 80, -1])
def test_tampered_secret_blob_rejected(context, position):
    blob = bytearray(export_secret_context(context, TEST_PASSPHRASE))
    blob[position] ^= 0x01
    with pytest.raises(InvalidPayloadError):
        import_secret_context(bytes(blob), TEST_PASSPHRASE)


@pytest.mark.parametrize("bad", [None, "text", b"", b"M2SK1" + b"\0" * 10])
def test_malformed_secret_blob_rejected(bad):
    with pytest.raises(InvalidPayloadError):
        import_secret_context(bad, TEST_PASSPHRASE)


@pytest.mark.parametrize("passphrase, error", [("short", ValueError), ("", ValueError),
                                               (None, TypeError), (12345678901234, TypeError)])
def test_weak_or_invalid_passphrase_rejected(context, passphrase, error):
    with pytest.raises(error):
        export_secret_context(context, passphrase)


def test_export_secret_requires_secret_key(client_context):
    with pytest.raises(InvalidContextError):
        export_secret_context(client_context, TEST_PASSPHRASE)


def test_secret_file_roundtrip(tmp_path, authority, client_context, server_context):
    path = tmp_path / "authority.m2sk"
    fp = authority.save(str(path), TEST_PASSPHRASE)
    restored = KeyAuthority.load(str(path), TEST_PASSPHRASE, expected_fingerprint=fp,
                                 min_clients=3)
    assert restored.fingerprint == authority.fingerprint and restored.min_clients == 3
    aggregate = aggregate_updates(make_envelopes(client_context, UPDATES, COUNTS),
                                  server_context, 1)
    np.testing.assert_allclose(restored.decrypt_aggregate(aggregate),
                               np.average(UPDATES, axis=0, weights=COUNTS), atol=ATOL)
    with pytest.raises(FileExistsError):
        authority.save(str(path), TEST_PASSPHRASE)


def test_secret_file_fingerprint_mismatch(tmp_path, context, other_context):
    path = tmp_path / "k.m2sk"
    save_secret_context(context, str(path), TEST_PASSPHRASE)
    with pytest.raises(KeyMismatchError):
        load_secret_context(str(path), TEST_PASSPHRASE,
                            expected_fingerprint=context_fingerprint(other_context))


def test_secret_file_refused_inside_git_repo(tmp_path, context):
    (tmp_path / ".git").mkdir()
    target = tmp_path / "keys" / "authority.m2sk"
    target.parent.mkdir()
    with pytest.raises(SecretKeyExposureError, match="git"):
        save_secret_context(context, str(target), TEST_PASSPHRASE)
    assert not target.exists()


def test_secret_file_requires_suffix(tmp_path, context):
    with pytest.raises(ValueError, match=".m2sk"):
        save_secret_context(context, str(tmp_path / "key.bin"), TEST_PASSPHRASE)


def test_missing_secret_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_secret_context(str(tmp_path / "missing.m2sk"), TEST_PASSPHRASE)


def test_error_hierarchy():
    for err in (InvalidContextError, IncompatibleContextError, KeyMismatchError,
                InvalidPayloadError, MetadataError):
        assert issubclass(err, ValueError)
    for err in (InvalidContextError, IncompatibleContextError, KeyMismatchError,
                SecretKeyExposureError, InvalidPayloadError, MetadataError,
                UnauthorizedDecryptionError):
        assert issubclass(err, KeyManagementError)


# ---- existing encryption regression --------------------------------------

def test_existing_encryption_functions_unchanged(context):
    encrypted = encrypt_model_weights(context, [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(decrypt_model_weights(context, encrypted),
                               [0.25, 0.5, 0.75, 1.0], atol=ATOL)


def test_existing_fedavg_with_loaded_public_context(context, server_context):
    vectors = [ts.ckks_vector_from(server_context,
                                   encrypt_model_weights(context, w).serialize())
               for w in ([0.0, 0.0], [4.0, 8.0])]
    result = encrypted_fedavg(vectors, [1, 3])
    np.testing.assert_allclose(
        decrypt_model_weights(context, ts.ckks_vector_from(context, result.serialize())),
        [3.0, 6.0], atol=ATOL,
    )
