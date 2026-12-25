
"""
Module 2: FHE Key Management for TenSEAL CKKS

Intended architecture
    1. Clients encrypt their updates with the shared PUBLIC CKKS context
       and send them in an "update" envelope (``seal_update``).
    2. The aggregation server (Module 3) receives the envelopes.
    3. The server validates the permitted metadata and context/ciphertext
       compatibility (``aggregate_updates``).
    4. The server aggregates the ciphertexts with ``encrypted_fedavg``
       WITHOUT decrypting anything. It holds only the public context and
       refuses to run with a context that contains a secret key.
    5. Only the authorized decryptor (``KeyAuthority``) can decrypt, and
       only "aggregate" envelopes that pass its policy
       (``KeyAuthority.decrypt_aggregate``). Individual client updates
       are never decrypted.

Why fingerprints and compatibility checks
    TenSEAL does not detect mismatched contexts: a ciphertext loaded into
    a different CKKS context with the same parameters loads fine and
    decrypts to garbage (about 1e31), with no error (verified on
    TenSEAL 0.3.18). Each key therefore has a fingerprint (SHA-256 of the
    public key serialization) carried in every envelope, and the CKKS
    parameters and ciphertext properties (level, scale, size) are checked.

Formats
    Public context   TenSEAL ``Context.serialize(save_secret_key=False)``.
                     Galois and relinearization keys are omitted by default
                     (FedAvg needs neither): 464 KB instead of ~35 MB.
    Envelope         b"M2EV1" + 32-byte key fingerprint + 4-byte header
                     length (big-endian) + UTF-8 JSON header + CKKSVector
                     bytes. The header holds only the permitted metadata
                     (see UPDATE_FIELDS / AGGREGATE_FIELDS). It is NOT
                     signed or encrypted.
    Secret context   b"M2SK1" + fingerprint + 16-byte salt + 12-byte nonce +
                     AES-256-GCM(serialized private context), key derived
                     from a passphrase with scrypt; header authenticated.

Security scope
    These checks enforce the protocol against mistakes and against a
    server that follows the protocol but tries to learn more. They are
    NOT cryptographic enforcement against a malicious server: envelope
    metadata is not signed, so a malicious server could forge an
    "aggregate" envelope. See the README section "Key management
    limitations". This module is a prototype, not production-ready
    security.

Never commit, log or print a private context, its serialization or a
passphrase. Secret context files are refused inside a git working tree.
"""

import hashlib
import json
import math
import numbers
import os
import re
import struct
import tempfile

import tenseal as ts

try:
    from .encryption import create_encryption_context, decrypt_model_weights
    from .fhe_aggregation import encrypted_fedavg
except ImportError:
    from encryption import create_encryption_context, decrypt_model_weights
    from fhe_aggregation import encrypted_fedavg


ENVELOPE_MAGIC = b"M2EV1"
SECRET_MAGIC = b"M2SK1"
FINGERPRINT_BYTES = 32
HEADER_LENGTH_BYTES = 4
MAX_HEADER_BYTES = 1 << 20
SALT_BYTES = 16
NONCE_BYTES = 12
MIN_PASSPHRASE_LENGTH = 12
SECRET_FILE_SUFFIX = ".m2sk"
DEFAULT_MIN_CLIENTS = 2

UPDATE_FIELDS = frozenset({"kind", "client_id", "round_id", "num_samples", "length"})
AGGREGATE_FIELDS = frozenset({
    "kind", "round_id", "num_clients", "client_ids", "sample_counts",
    "contributors", "length",
})
_CLIENT_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")

# scrypt cost (about 32 MiB of memory per derivation).
_SCRYPT_N = 2 ** 15
_SCRYPT_R = 8
_SCRYPT_P = 1


# ---- errors -------------------------------------------------------------

class KeyManagementError(Exception):
    """Base class for key-management errors."""


class InvalidContextError(KeyManagementError, ValueError):
    """Context data is missing, corrupted or not a usable CKKS context."""


class IncompatibleContextError(KeyManagementError, ValueError):
    """Contexts or ciphertexts use different CKKS parameters, levels or scales."""


class SecretKeyExposureError(KeyManagementError):
    """A secret key appeared where only public material is allowed, or
    secret material would be written somewhere unsafe."""


class KeyMismatchError(KeyManagementError, ValueError):
    """Data belongs to a different key (fingerprint mismatch)."""


class InvalidPayloadError(KeyManagementError, ValueError):
    """An envelope or secret file is malformed, corrupted or cannot be opened."""


class MetadataError(InvalidPayloadError):
    """Envelope metadata is missing, not permitted or inconsistent."""


class UnauthorizedDecryptionError(KeyManagementError):
    """The decryption request violates the key authority's policy."""


# ---- small helpers ------------------------------------------------------

def _require_context(context, name="context"):
    if not isinstance(context, ts.Context):
        raise InvalidContextError(
            f"{name} must be a tenseal.Context, got {type(context).__name__}."
        )


def _require_bytes(data, what, error=InvalidContextError):
    if data is None:
        raise error(f"{what} is missing (got None).")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise error(f"{what} must be bytes, got {type(data).__name__}.")
    data = bytes(data)
    if not data:
        raise error(f"{what} is empty.")
    return data


def _is_int(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _fingerprint_digest(context):
    _require_context(context)
    if not context.has_public_key():
        raise InvalidContextError("Context has no public key.")
    public_key_only = context.serialize(
        save_public_key=True, save_secret_key=False,
        save_galois_keys=False, save_relin_keys=False,
    )
    return hashlib.sha256(public_key_only).digest()


def _check_ckks_usable(context):
    try:
        context.global_scale
        ts.ckks_vector(context, [0.0])
    except (ValueError, RuntimeError, TypeError) as exc:
        raise InvalidContextError(
            "Context is not a usable CKKS context "
            f"(missing global scale or wrong scheme): {exc}"
        ) from None


def _check_fingerprint(context, expected_fingerprint):
    if expected_fingerprint is None:
        return
    if not isinstance(expected_fingerprint, str):
        raise TypeError("expected_fingerprint must be a hex string.")
    actual = context_fingerprint(context)
    if actual != expected_fingerprint.lower():
        raise KeyMismatchError(
            f"Context fingerprint {actual[:16]}... does not match the "
            f"expected {expected_fingerprint[:16]}...: this is a different key."
        )


def _inside_git_worktree(path):
    directory = os.path.dirname(os.path.abspath(path))
    while True:
        if os.path.exists(os.path.join(directory, ".git")):
            return True
        parent = os.path.dirname(directory)
        if parent == directory:
            return False
        directory = parent


def _atomic_write(path, data, overwrite):
    path = os.path.abspath(path)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-",
                               suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        try:
            os.chmod(tmp, 0o600)  # owner-only on POSIX; limited effect on Windows
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _read_file(path, what):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{what} file not found: {path}")
    with open(path, "rb") as handle:
        return handle.read()


# ---- fingerprints and parameters -----------------------------------------

def context_fingerprint(context):
    """
    Hex SHA-256 fingerprint of a context's PUBLIC key. Identical for a
    private context and all its public copies; different for independently
    generated keys. Safe to log and share.
    """
    return _fingerprint_digest(context).hex()


def context_parameters(context):
    """
    CKKS parameters of a context, read through TenSEAL's SEAL bindings:

        {"scheme", "poly_modulus_degree", "coeff_modulus_bits",
         "levels", "global_scale"}

    ``coeff_modulus_bits`` is the total bit count of the key-level modulus
    and ``levels`` the chain index of the first data level.
    """
    _require_context(context)
    try:
        seal = context.seal_context().data
        key_data = seal.key_context_data()
        params = {
            "scheme": str(key_data.parms().scheme()),
            "poly_modulus_degree": int(key_data.parms().poly_modulus_degree()),
            "coeff_modulus_bits": int(key_data.total_coeff_modulus_bit_count()),
            "levels": int(seal.first_context_data().chain_index()),
        }
    except (ValueError, RuntimeError, TypeError, AttributeError) as exc:
        raise InvalidContextError(f"Cannot read context parameters: {exc}") from None
    try:
        params["global_scale"] = float(context.global_scale)
    except ValueError:
        params["global_scale"] = None
    return params


def check_context_compatibility(context, reference):
    """
    Check that ``context`` can be used with ciphertexts made under
    ``reference``: same CKKS parameters AND the same key.

    Raises:
        IncompatibleContextError: different scheme/parameters/scale.
        KeyMismatchError: same parameters but a different key.
    """
    ours, theirs = context_parameters(context), context_parameters(reference)
    differences = {k: (ours[k], theirs[k]) for k in ours if ours[k] != theirs[k]}
    if differences:
        raise IncompatibleContextError(
            f"CKKS contexts are incompatible: {differences}"
        )
    if _fingerprint_digest(context) != _fingerprint_digest(reference):
        raise KeyMismatchError(
            "Contexts have the same parameters but different keys; "
            "they are not interchangeable."
        )


def check_ciphertext_compatibility(vector, context):
    """
    Check that every ciphertext in ``vector`` is a FRESH encryption that
    ``context`` can aggregate: same polynomial degree, top data level
    (full multiplicative depth available), the context's global scale,
    two polynomials (relinearized) and not transparent.

    Raises:
        IncompatibleContextError
    """
    if not isinstance(vector, ts.CKKSVector):
        raise InvalidPayloadError("Expected a tenseal.CKKSVector.")
    seal = context.seal_context().data
    first_parms = list(seal.first_parms_id())
    degree = int(seal.key_context_data().parms().poly_modulus_degree())
    scale = float(context.global_scale)
    for index, ct in enumerate(vector.ciphertext()):
        if ct.is_transparent():
            raise IncompatibleContextError(f"Ciphertext {index} is transparent.")
        if int(ct.poly_modulus_degree()) != degree:
            raise IncompatibleContextError(
                f"Ciphertext {index} has polynomial degree "
                f"{ct.poly_modulus_degree()}, expected {degree}."
            )
        if list(ct.parms_id()) != first_parms:
            raise IncompatibleContextError(
                f"Ciphertext {index} is not at the top data level "
                "(not a fresh encryption)."
            )
        if not math.isclose(float(ct.scale), scale, rel_tol=1e-9):
            raise IncompatibleContextError(
                f"Ciphertext {index} has scale {ct.scale}, expected {scale}."
            )
        if int(ct.size()) != 2:
            raise IncompatibleContextError(
                f"Ciphertext {index} has {ct.size()} polynomials, expected 2."
            )


# ---- public context -----------------------------------------------------

def export_public_context(context, include_galois_keys=False,
                          include_relin_keys=False):
    """
    Serialize the PUBLIC part of a context for clients and the server.
    The secret key is never included; the output is re-checked.

    Raises:
        InvalidContextError: not a context, no public key, or a requested
            optional key is missing.
        SecretKeyExposureError: the output would contain a secret key.
    """
    _require_context(context)
    if not context.has_public_key():
        raise InvalidContextError("Context has no public key to export.")
    if include_galois_keys and not context.has_galois_keys():
        raise InvalidContextError("Context has no Galois keys to export.")
    if include_relin_keys and not context.has_relin_keys():
        raise InvalidContextError("Context has no relinearization keys to export.")

    data = context.serialize(
        save_public_key=True, save_secret_key=False,
        save_galois_keys=include_galois_keys, save_relin_keys=include_relin_keys,
    )
    if ts.context_from(data).has_secret_key():
        raise SecretKeyExposureError("Exported context contains a secret key.")
    return data


def load_public_context(data, expected_fingerprint=None, expected_parameters=None):
    """
    Load and validate a public context received from the key authority.

    Args:
        data: bytes from ``export_public_context``.
        expected_fingerprint: hex fingerprint obtained from the key
            authority over a trusted channel. Strongly recommended.
        expected_parameters: optional dict (subset of
            ``context_parameters`` keys) the context must match.

    Raises:
        InvalidContextError: missing, corrupted or non-CKKS data, no public key.
        SecretKeyExposureError: the data contains a secret key.
        KeyMismatchError: fingerprint differs from ``expected_fingerprint``.
        IncompatibleContextError: parameters differ from ``expected_parameters``.
    """
    data = _require_bytes(data, "Public context data")
    try:
        context = ts.context_from(data)
    except (ValueError, RuntimeError, TypeError) as exc:
        raise InvalidContextError(
            f"Public context data is corrupted or not a TenSEAL context: {exc}"
        ) from None

    if context.has_secret_key():
        raise SecretKeyExposureError(
            "Received 'public' context contains a SECRET KEY. Refusing to use "
            "it; the sender must export with export_public_context()."
        )
    if not context.has_public_key():
        raise InvalidContextError("Public context has no public key.")
    _check_ckks_usable(context)
    _check_fingerprint(context, expected_fingerprint)

    if expected_parameters is not None:
        actual = context_parameters(context)
        unknown = set(expected_parameters) - set(actual)
        if unknown:
            raise ValueError(f"Unknown parameter names: {sorted(unknown)}")
        differences = {k: (actual[k], v) for k, v in expected_parameters.items()
                       if actual[k] != v}
        if differences:
            raise IncompatibleContextError(
                f"Public context parameters differ from expected: {differences}"
            )
    return context


def save_public_context(context, path, overwrite=False, **export_options):
    """Write a public context to ``path``; returns its fingerprint."""
    data = export_public_context(context, **export_options)
    _atomic_write(path, data, overwrite)
    return context_fingerprint(context)


def load_public_context_file(path, expected_fingerprint=None,
                             expected_parameters=None):
    """Load a public context written by ``save_public_context``."""
    return load_public_context(_read_file(path, "Public context"),
                               expected_fingerprint, expected_parameters)


# ---- envelopes ----------------------------------------------------------

def _validate_metadata(meta):
    kind = meta.get("kind")
    if kind == "update":
        fields = UPDATE_FIELDS
    elif kind == "aggregate":
        fields = AGGREGATE_FIELDS
    else:
        raise MetadataError(f"Unknown envelope kind: {kind!r}.")

    missing, extra = fields - meta.keys(), meta.keys() - fields
    if missing or extra:
        raise MetadataError(
            f"Envelope metadata fields not permitted or missing "
            f"(missing={sorted(missing)}, not permitted={sorted(extra)})."
        )

    def positive_int(name, value, allow_zero=False):
        if not _is_int(value) or value < (0 if allow_zero else 1):
            raise MetadataError(f"{name} must be a {'non-negative' if allow_zero else 'positive'} integer.")

    def client_id(value):
        if not isinstance(value, str) or not _CLIENT_ID.match(value):
            raise MetadataError(
                "client_id must be 1-64 characters from [A-Za-z0-9_.-]."
            )

    positive_int("round_id", meta["round_id"], allow_zero=True)
    positive_int("length", meta["length"])

    if kind == "update":
        client_id(meta["client_id"])
        positive_int("num_samples", meta["num_samples"])
        return

    positive_int("num_clients", meta["num_clients"])
    lists = ("client_ids", "sample_counts", "contributors")
    for name in lists:
        if not isinstance(meta[name], list):
            raise MetadataError(f"{name} must be a list.")
        if len(meta[name]) != meta["num_clients"]:
            raise MetadataError(f"{name} must have num_clients entries.")
    for value in meta["client_ids"]:
        client_id(value)
    for value in meta["sample_counts"]:
        positive_int("sample count", value)
    for value in meta["contributors"]:
        if not isinstance(value, str) or not _HEX_DIGEST.match(value):
            raise MetadataError("contributors must be SHA-256 hex digests.")
    if len(set(meta["client_ids"])) != len(meta["client_ids"]):
        raise MetadataError("Duplicate client_id in aggregate metadata.")
    if len(set(meta["contributors"])) != len(meta["contributors"]):
        raise MetadataError("Duplicate contributor in aggregate metadata.")


def _build_envelope(digest, meta, ciphertext_bytes):
    _validate_metadata(meta)
    header = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return (ENVELOPE_MAGIC + digest + struct.pack(">I", len(header))
            + header + ciphertext_bytes)


def read_envelope(data):
    """
    Parse an envelope WITHOUT decrypting or loading the ciphertext.

    Returns:
        dict with "fingerprint" (hex), "metadata" (validated dict),
        "ciphertext" (bytes) and "digest" (hex SHA-256 of the envelope).

    Raises:
        InvalidPayloadError / MetadataError
    """
    data = _require_bytes(data, "Envelope", InvalidPayloadError)
    fixed = len(ENVELOPE_MAGIC) + FINGERPRINT_BYTES + HEADER_LENGTH_BYTES
    if len(data) <= fixed or not data.startswith(ENVELOPE_MAGIC):
        raise InvalidPayloadError("Not a Module 2 envelope.")

    digest = data[len(ENVELOPE_MAGIC):len(ENVELOPE_MAGIC) + FINGERPRINT_BYTES]
    (header_len,) = struct.unpack(">I", data[fixed - HEADER_LENGTH_BYTES:fixed])
    if header_len == 0 or header_len > MAX_HEADER_BYTES or fixed + header_len >= len(data):
        raise InvalidPayloadError("Envelope header length is invalid.")
    try:
        meta = json.loads(data[fixed:fixed + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise MetadataError("Envelope header is not valid JSON.") from None
    if not isinstance(meta, dict):
        raise MetadataError("Envelope header must be a JSON object.")
    _validate_metadata(meta)

    return {
        "fingerprint": digest.hex(),
        "metadata": meta,
        "ciphertext": data[fixed + header_len:],
        "digest": hashlib.sha256(data).hexdigest(),
    }


def _load_vector(ciphertext_bytes, context, expected_length):
    try:
        vector = ts.ckks_vector_from(context, ciphertext_bytes)
    except (ValueError, RuntimeError, TypeError) as exc:
        raise InvalidPayloadError(f"Ciphertext data is corrupted: {exc}") from None
    if vector.size() != expected_length:
        raise MetadataError(
            f"Ciphertext holds {vector.size()} values but metadata says "
            f"{expected_length}."
        )
    return vector


def seal_update(encrypted_vector, client_id, round_id, num_samples):
    """
    Client side: wrap an encrypted update with its key fingerprint and the
    permitted metadata (client_id, round_id, num_samples, length).

    The metadata travels in PLAINTEXT; do not put sensitive data in
    client_id.

    Raises:
        InvalidPayloadError: not a CKKSVector.
        MetadataError: invalid metadata.
        IncompatibleContextError: not a fresh, compatible ciphertext.
    """
    if not isinstance(encrypted_vector, ts.CKKSVector):
        raise InvalidPayloadError(
            "Only tenseal.CKKSVector objects can be sealed, "
            f"got {type(encrypted_vector).__name__}."
        )
    context = encrypted_vector.context()
    check_ciphertext_compatibility(encrypted_vector, context)
    meta = {
        "kind": "update",
        "client_id": client_id,
        "round_id": round_id,
        "num_samples": num_samples,
        "length": encrypted_vector.size(),
    }
    return _build_envelope(_fingerprint_digest(context), meta,
                           encrypted_vector.serialize())


# ---- aggregation server (Module 3 side) ----------------------------------

def aggregate_updates(envelopes, public_context, round_id,
                      expected_fingerprint=None, min_clients=DEFAULT_MIN_CLIENTS):
    """
    Server side: validate client update envelopes and aggregate them
    with ``encrypted_fedavg`` WITHOUT decrypting anything.

    Checks, in order:
        * the server context is public (no secret key), usable CKKS and,
          if given, has ``expected_fingerprint``;
        * at least ``min_clients`` envelopes;
        * each envelope: kind "update", permitted metadata only, same key
          fingerprint as the server context, matching ``round_id``,
          unique client_id, not a replayed (identical) envelope;
        * each ciphertext: loads, length matches metadata and the other
          clients, fresh top-level ciphertext at the context's scale.

    Returns:
        bytes: an "aggregate" envelope for the key authority.

    Raises:
        SecretKeyExposureError, InvalidContextError, KeyMismatchError,
        IncompatibleContextError, InvalidPayloadError, MetadataError.
    """
    _require_context(public_context, "public_context")
    if public_context.has_secret_key():
        raise SecretKeyExposureError(
            "The aggregation server must not hold a secret key. Load the "
            "public context with load_public_context()."
        )
    _check_ckks_usable(public_context)
    _check_fingerprint(public_context, expected_fingerprint)

    if not _is_int(min_clients) or min_clients < 1:
        raise ValueError("min_clients must be a positive integer.")
    if not _is_int(round_id) or round_id < 0:
        raise ValueError("round_id must be a non-negative integer.")
    if envelopes is None or isinstance(envelopes, (bytes, bytearray, str)):
        raise TypeError("envelopes must be a list of envelope bytes.")
    envelopes = list(envelopes)
    if len(envelopes) < min_clients:
        raise MetadataError(
            f"Need at least {min_clients} client updates, got {len(envelopes)}."
        )

    server_digest = _fingerprint_digest(public_context).hex()
    vectors, client_ids, counts, contributors = [], [], [], []
    length = None

    for index, raw in enumerate(envelopes):
        envelope = read_envelope(raw)
        meta = envelope["metadata"]
        if meta["kind"] != "update":
            raise MetadataError(f"Envelope {index} is not a client update.")
        if envelope["fingerprint"] != server_digest:
            raise KeyMismatchError(
                f"Envelope {index} was encrypted under a different key."
            )
        if meta["round_id"] != round_id:
            raise MetadataError(
                f"Envelope {index} is for round {meta['round_id']}, "
                f"expected {round_id}."
            )
        if meta["client_id"] in client_ids:
            raise MetadataError(f"Duplicate client_id {meta['client_id']!r}.")
        if envelope["digest"] in contributors:
            raise MetadataError(f"Envelope {index} is a replayed duplicate.")
        if length is None:
            length = meta["length"]
        elif meta["length"] != length:
            raise MetadataError(
                f"Envelope {index} has length {meta['length']}, expected {length}."
            )

        vector = _load_vector(envelope["ciphertext"], public_context, length)
        check_ciphertext_compatibility(vector, public_context)

        vectors.append(vector)
        client_ids.append(meta["client_id"])
        counts.append(meta["num_samples"])
        contributors.append(envelope["digest"])

    aggregate = encrypted_fedavg(vectors, counts)

    meta = {
        "kind": "aggregate",
        "round_id": round_id,
        "num_clients": len(vectors),
        "client_ids": client_ids,
        "sample_counts": counts,
        "contributors": contributors,
        "length": length,
    }
    return _build_envelope(bytes.fromhex(server_digest), meta, aggregate.serialize())


# ---- secret context storage (authorized decryptor only) -------------------

def _derive_key(passphrase, salt):
    if isinstance(passphrase, str):
        passphrase = passphrase.encode("utf-8")
    if not isinstance(passphrase, (bytes, bytearray)):
        raise TypeError("passphrase must be str or bytes.")
    if len(passphrase) < MIN_PASSPHRASE_LENGTH:
        raise ValueError(
            f"passphrase must be at least {MIN_PASSPHRASE_LENGTH} characters."
        )
    try:
        from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    except ImportError:
        raise KeyManagementError(
            "Encrypted secret-key storage needs the 'cryptography' package "
            "(pip install cryptography)."
        ) from None
    return Scrypt(salt=salt, length=32, n=_SCRYPT_N, r=_SCRYPT_R,
                  p=_SCRYPT_P).derive(bytes(passphrase))


def export_secret_context(context, passphrase):
    """
    Encrypt a PRIVATE context with a passphrase (scrypt + AES-256-GCM).
    The passphrase must come from a secure source (prompt, OS keystore,
    secret manager), never from source code or a config file.
    """
    _require_context(context)
    if not context.has_secret_key():
        raise InvalidContextError("Context has no secret key to export.")
    salt = os.urandom(SALT_BYTES)
    key = _derive_key(passphrase, salt)  # validates passphrase and dependency
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    nonce = os.urandom(NONCE_BYTES)
    header = SECRET_MAGIC + _fingerprint_digest(context)
    plaintext = context.serialize(save_public_key=True, save_secret_key=True,
                                  save_galois_keys=False, save_relin_keys=False)
    return header + salt + nonce + AESGCM(key).encrypt(nonce, plaintext, header)


def import_secret_context(blob, passphrase, expected_fingerprint=None):
    """
    Decrypt a blob from ``export_secret_context``.

    Raises:
        InvalidPayloadError: wrong passphrase, tampered or malformed blob.
        KeyMismatchError: fingerprint differs from ``expected_fingerprint``.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise InvalidPayloadError(
            f"Secret context blob must be bytes, got {type(blob).__name__}."
        )
    blob = bytes(blob)
    header_len = len(SECRET_MAGIC) + FINGERPRINT_BYTES
    if len(blob) < header_len + SALT_BYTES + NONCE_BYTES + 16 or \
            not blob.startswith(SECRET_MAGIC):
        raise InvalidPayloadError("Not an encrypted Module 2 secret context.")

    header = blob[:header_len]
    salt = blob[header_len:header_len + SALT_BYTES]
    nonce = blob[header_len + SALT_BYTES:header_len + SALT_BYTES + NONCE_BYTES]
    sealed = blob[header_len + SALT_BYTES + NONCE_BYTES:]
    key = _derive_key(passphrase, salt)  # validates passphrase and dependency
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    try:
        plaintext = AESGCM(key).decrypt(nonce, sealed, header)
    except InvalidTag:
        raise InvalidPayloadError(
            "Cannot decrypt secret context: wrong passphrase or the data was modified."
        ) from None

    context = ts.context_from(plaintext)
    if not context.has_secret_key():
        raise InvalidPayloadError("Decrypted context has no secret key.")
    if _fingerprint_digest(context) != header[len(SECRET_MAGIC):]:
        raise InvalidPayloadError("Secret context does not match its header.")
    _check_ckks_usable(context)
    _check_fingerprint(context, expected_fingerprint)
    return context


def save_secret_context(context, path, passphrase, overwrite=False,
                        allow_inside_git_repo=False):
    """
    Write a passphrase-encrypted private context to ``path`` (must end
    with ``.m2sk``). Refuses paths inside a git working tree unless
    ``allow_inside_git_repo=True``.
    """
    if not str(path).endswith(SECRET_FILE_SUFFIX):
        raise ValueError(f"Secret context files must end with '{SECRET_FILE_SUFFIX}'.")
    if not allow_inside_git_repo and _inside_git_worktree(path):
        raise SecretKeyExposureError(
            "Refusing to write a secret context inside a git working tree. "
            "Store it outside the repository (or in a secret manager)."
        )
    _atomic_write(path, export_secret_context(context, passphrase), overwrite)
    return context_fingerprint(context)


def load_secret_context(path, passphrase, expected_fingerprint=None):
    """Load a private context written by ``save_secret_context``."""
    return import_secret_context(_read_file(path, "Secret context"),
                                 passphrase, expected_fingerprint)


# ---- key authority (authorized decryptor) ---------------------------------

class KeyAuthority:
    """
    The authorized decryptor and the only holder of the secret key.

    It decrypts ONLY "aggregate" envelopes, and only if:
        * the envelope is under this authority's key;
        * the metadata is well formed and self-consistent;
        * at least ``min_clients`` distinct clients contributed;
        * no client's share of the total sample count exceeds
          ``max_client_weight_share`` (if set);
        * the round has not been decrypted before (blocks differencing
          two aggregates of the same round).
    Individual client updates are never decrypted.

    The private context lives in a name-mangled attribute, ``repr`` shows
    only the fingerprint and the object cannot be pickled. This prevents
    accidental exposure, not a malicious process on the same machine.
    """

    def __init__(self, private_context=None, min_clients=DEFAULT_MIN_CLIENTS,
                 max_client_weight_share=None):
        if private_context is None:
            private_context = create_encryption_context()
        _require_context(private_context, "private_context")
        if not private_context.has_secret_key():
            raise InvalidContextError(
                "KeyAuthority needs a private context (with a secret key)."
            )
        _check_ckks_usable(private_context)
        if not _is_int(min_clients) or min_clients < 2:
            raise ValueError("min_clients must be an integer >= 2.")
        if max_client_weight_share is not None and not (
            isinstance(max_client_weight_share, numbers.Real)
            and not isinstance(max_client_weight_share, bool)
            and 0 < max_client_weight_share <= 1
        ):
            raise ValueError("max_client_weight_share must be in (0, 1] or None.")

        self.__context = private_context
        self._fingerprint = context_fingerprint(private_context)
        self._min_clients = int(min_clients)
        self._max_share = max_client_weight_share
        self._decrypted_rounds = set()

    @property
    def fingerprint(self):
        return self._fingerprint

    @property
    def min_clients(self):
        return self._min_clients

    def parameters(self):
        return context_parameters(self.__context)

    def export_public_context(self, **options):
        return export_public_context(self.__context, **options)

    def save_public_context(self, path, overwrite=False, **options):
        return save_public_context(self.__context, path, overwrite, **options)

    def decrypt_aggregate(self, envelope_bytes, expected_round_id=None):
        """
        Decrypt an aggregate envelope produced by ``aggregate_updates``.

        Returns:
            list[float]: the decrypted aggregate (flat).

        Raises:
            UnauthorizedDecryptionError: individual update, too few
                clients, weight share too high, or round already decrypted.
            KeyMismatchError: envelope under a different key.
            InvalidPayloadError / MetadataError: malformed envelope.
        """
        envelope = read_envelope(envelope_bytes)
        meta = envelope["metadata"]

        if meta["kind"] != "aggregate":
            raise UnauthorizedDecryptionError(
                "Refusing to decrypt an individual client update: only "
                "aggregates are decrypted."
            )
        if envelope["fingerprint"] != self._fingerprint:
            raise KeyMismatchError("Aggregate was encrypted under a different key.")
        if expected_round_id is not None and meta["round_id"] != expected_round_id:
            raise UnauthorizedDecryptionError(
                f"Aggregate is for round {meta['round_id']}, "
                f"expected {expected_round_id}."
            )
        if meta["num_clients"] < self._min_clients:
            raise UnauthorizedDecryptionError(
                f"Aggregate has {meta['num_clients']} client(s); at least "
                f"{self._min_clients} are required."
            )
        if self._max_share is not None:
            share = max(meta["sample_counts"]) / sum(meta["sample_counts"])
            if share > self._max_share:
                raise UnauthorizedDecryptionError(
                    f"One client holds {share:.1%} of the weight, above the "
                    f"allowed {self._max_share:.1%}."
                )
        if meta["round_id"] in self._decrypted_rounds:
            raise UnauthorizedDecryptionError(
                f"Round {meta['round_id']} was already decrypted; a second "
                "aggregate for the same round could reveal individual updates."
            )

        vector = _load_vector(envelope["ciphertext"], self.__context, meta["length"])
        values = decrypt_model_weights(self.__context, vector)
        self._decrypted_rounds.add(meta["round_id"])
        return values

    def save(self, path, passphrase, overwrite=False, allow_inside_git_repo=False):
        return save_secret_context(self.__context, path, passphrase,
                                   overwrite, allow_inside_git_repo)

    @classmethod
    def load(cls, path, passphrase, expected_fingerprint=None, **policy):
        return cls(load_secret_context(path, passphrase, expected_fingerprint),
                   **policy)

    def __repr__(self):
        return (f"KeyAuthority(fingerprint={self._fingerprint[:16]}..., "
                f"min_clients={self._min_clients})")

    def __reduce__(self):
        raise TypeError("KeyAuthority holds a secret key and cannot be pickled.")


if __name__ == "__main__":
    import numpy as np

    try:
        from encryption import encrypt_model_weights
    except ImportError:
        from .encryption import encrypt_model_weights

    authority = KeyAuthority(min_clients=2)
    public_bytes = authority.export_public_context()
    print("Key authority:", authority)
    print(f"Public context: {len(public_bytes):,} bytes, contains secret key: "
          f"{ts.context_from(public_bytes).has_secret_key()}")

    client_ctx = load_public_context(public_bytes, authority.fingerprint)
    server_ctx = load_public_context(public_bytes, authority.fingerprint)

    updates = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    counts = [100, 300, 600]
    envelopes = [
        seal_update(encrypt_model_weights(client_ctx, u), f"client-{i}", 1, n)
        for i, (u, n) in enumerate(zip(updates, counts))
    ]

    aggregate = aggregate_updates(envelopes, server_ctx, round_id=1,
                                  expected_fingerprint=authority.fingerprint)
    print("Server metadata:", read_envelope(aggregate)["metadata"]["client_ids"])

    result = authority.decrypt_aggregate(aggregate, expected_round_id=1)
    print("Decrypted aggregate:", np.round(result, 6).tolist())
    print("Expected:           ", np.round(np.average(updates, axis=0, weights=counts), 6).tolist())

    for label, attempt in (
        ("individual update", lambda: authority.decrypt_aggregate(envelopes[0])),
        ("same round again", lambda: authority.decrypt_aggregate(aggregate)),
        ("server with a private context",
         lambda: aggregate_updates(envelopes, create_encryption_context(), 1)),
    ):
        try:
            attempt()
        except KeyManagementError as exc:
            print(f"Refused ({label}): {type(exc).__name__}")
