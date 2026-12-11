from hashlib import sha3_256, sha3_512, shake_256
from random import Random
from unittest.mock import patch

import pytest

from ml_kem.kem import (
    ml_kem_decaps_internal,
    ml_kem_encaps_internal,
    ml_kem_keygen_internal,
)
from ml_kem.kpke import (
    kpke_decrypt,
    kpke_encrypt,
    kpke_keygen,
)
from ml_kem.params import (
    ML_KEM_512,
    ML_KEM_768,
    ML_KEM_1024,
    ParameterSet,
)

PARAMETER_SETS = [
    ML_KEM_512,
    ML_KEM_768,
    ML_KEM_1024,
]

MESSAGES = [
    bytes(32),
    b"\xff" * 32,
    b"\x55" * 32,
    b"\xaa" * 32,
    bytes(range(32)),
    bytes(range(255, 223, -1)),
]


# ============================================================
# Helper functions
# ============================================================


def flip_bit(data: bytes, bit: int) -> bytes:
    """Flip a single bit in a byte array."""
    result = bytearray(data)
    result[bit // 8] ^= 1 << (bit % 8)
    return bytes(result)


# ============================================================
# ML-KEM.KeyGen_internal: Basic properties
# ============================================================


@pytest.mark.parametrize(
    ("params", "ek_size", "dk_size"),
    [
        (ML_KEM_512, 800, 1632),
        (ML_KEM_768, 1184, 2400),
        (ML_KEM_1024, 1568, 3168),
    ],
)
def test_ml_kem_keygen_internal_size(
    params: ParameterSet,
    ek_size: int,
    dk_size: int,
) -> None:
    ek, dk = ml_kem_keygen_internal(params, bytes(32), bytes(32))

    assert isinstance(ek, bytes)
    assert isinstance(dk, bytes)

    assert len(ek) == ek_size
    assert len(dk) == dk_size

    assert len(ek) == params.encapsulation_key_size
    assert len(dk) == params.decapsulation_key_size


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_keygen_internal_deterministic(
    params: ParameterSet,
) -> None:
    d = bytes(range(32))
    z = bytes(range(32, 64))

    assert ml_kem_keygen_internal(params, d, z) == ml_kem_keygen_internal(params, d, z)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_keygen_internal_different_d(
    params: ParameterSet,
) -> None:
    z = bytes(32)

    ek1, dk1 = ml_kem_keygen_internal(params, bytes(32), z)
    ek2, dk2 = ml_kem_keygen_internal(params, b"\x01" * 32, z)

    assert ek1 != ek2
    assert dk1 != dk2


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_keygen_internal_different_z(
    params: ParameterSet,
) -> None:
    d = bytes(32)

    z1 = bytes(32)
    z2 = b"\xff" * 32

    ek1, dk1 = ml_kem_keygen_internal(params, d, z1)
    ek2, dk2 = ml_kem_keygen_internal(params, d, z2)

    # z must not affect the K-PKE key pair.
    assert ek1 == ek2
    assert dk1[:-32] == dk2[:-32]

    assert dk1[-32:] == z1
    assert dk2[-32:] == z2


# ============================================================
# ML-KEM.KeyGen_internal: Key structure
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
def test_ml_kem_keygen_internal_key_structure(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)
    d = rng.randbytes(32)
    z = rng.randbytes(32)

    ek, dk = ml_kem_keygen_internal(params, d, z)
    ek_pke, dk_pke = kpke_keygen(params, d)

    k = params.k

    # Encapsulation key.
    assert ek == ek_pke

    # K-PKE decryption key.
    assert dk[: 384 * k] == dk_pke

    # K-PKE encryption key.
    assert dk[384 * k : 768 * k + 32] == ek

    # Hash of the encapsulation key.
    assert dk[768 * k + 32 : 768 * k + 64] == (sha3_256(ek).digest())

    # Implicit rejection seed.
    assert dk[768 * k + 64 : 768 * k + 96] == z


# ============================================================
# ML-KEM.Encaps_internal: Basic properties
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_internal_size(
    params: ParameterSet,
) -> None:
    ek, _ = ml_kem_keygen_internal(params, bytes(32), bytes(32))

    shared_secret, c = ml_kem_encaps_internal(params, ek, bytes(32))

    assert isinstance(shared_secret, bytes)
    assert isinstance(c, bytes)

    assert len(shared_secret) == 32
    assert len(c) == params.ciphertext_size


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_internal_deterministic(
    params: ParameterSet,
) -> None:
    ek, _ = ml_kem_keygen_internal(params, bytes(32), bytes(32))
    m = bytes(range(32))

    assert ml_kem_encaps_internal(params, ek, m) == ml_kem_encaps_internal(
        params, ek, m
    )


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_internal_different_messages(
    params: ParameterSet,
) -> None:
    ek, _ = ml_kem_keygen_internal(params, bytes(32), bytes(32))

    shared_secret1, c1 = ml_kem_encaps_internal(params, ek, bytes(32))
    shared_secret2, c2 = ml_kem_encaps_internal(params, ek, b"\xff" * 32)

    assert shared_secret1 != shared_secret2
    assert c1 != c2


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_internal_different_keys(
    params: ParameterSet,
) -> None:
    ek1, _ = ml_kem_keygen_internal(params, bytes(32), bytes(32))
    ek2, _ = ml_kem_keygen_internal(params, b"\x01" * 32, bytes(32))

    m = bytes(range(32))

    shared_secret1, c1 = ml_kem_encaps_internal(params, ek1, m)
    shared_secret2, c2 = ml_kem_encaps_internal(params, ek2, m)

    assert shared_secret1 != shared_secret2
    assert c1 != c2


# ============================================================
# ML-KEM.Encaps_internal: Reference computation
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
def test_ml_kem_encaps_internal_reference(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)

    d = rng.randbytes(32)
    z = rng.randbytes(32)
    m = rng.randbytes(32)

    ek, _ = ml_kem_keygen_internal(params, d, z)

    shared_secret, c = ml_kem_encaps_internal(params, ek, m)

    # Independently derive K and r using hashlib.
    h_ek = sha3_256(ek).digest()
    digest = sha3_512(m + h_ek).digest()

    expected_secret = digest[:32]
    expected_r = digest[32:]

    expected_c = kpke_encrypt(params, ek, m, expected_r)

    assert shared_secret == expected_secret
    assert c == expected_c


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
def test_ml_kem_encaps_internal_plaintext(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)

    d = rng.randbytes(32)
    z = rng.randbytes(32)
    m = rng.randbytes(32)

    ek, dk = ml_kem_keygen_internal(params, d, z)

    _, c = ml_kem_encaps_internal(params, ek, m)

    dk_pke = dk[: 384 * params.k]

    assert kpke_decrypt(params, dk_pke, c) == m


# ============================================================
# ML-KEM.Decaps_internal: Successful decapsulation
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("m", MESSAGES)
def test_ml_kem_internal_roundtrip(
    params: ParameterSet,
    m: bytes,
) -> None:
    d = bytes(range(32))
    z = bytes(range(32, 64))

    ek, dk = ml_kem_keygen_internal(params, d, z)

    shared_secret, c = ml_kem_encaps_internal(params, ek, m)

    recovered_secret = ml_kem_decaps_internal(params, dk, c)

    assert isinstance(recovered_secret, bytes)
    assert len(recovered_secret) == 32
    assert recovered_secret == shared_secret


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(30))
def test_ml_kem_internal_random_roundtrip(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)

    d = rng.randbytes(32)
    z = rng.randbytes(32)
    m = rng.randbytes(32)

    ek, dk = ml_kem_keygen_internal(params, d, z)

    shared_secret, c = ml_kem_encaps_internal(params, ek, m)

    assert ml_kem_decaps_internal(params, dk, c) == shared_secret


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_internal_deterministic(
    params: ParameterSet,
) -> None:
    ek, dk = ml_kem_keygen_internal(params, bytes(32), bytes(32))

    _, c = ml_kem_encaps_internal(params, ek, bytes(32))

    assert ml_kem_decaps_internal(params, dk, c) == ml_kem_decaps_internal(
        params, dk, c
    )


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_internal_valid_independent_of_z(
    params: ParameterSet,
) -> None:
    d = bytes(range(32))
    m = bytes(range(32, 64))

    ek, dk1 = ml_kem_keygen_internal(params, d, bytes(32))
    _, dk2 = ml_kem_keygen_internal(params, d, b"\xff" * 32)

    shared_secret, c = ml_kem_encaps_internal(params, ek, m)

    assert ml_kem_decaps_internal(params, dk1, c) == shared_secret

    assert ml_kem_decaps_internal(params, dk2, c) == shared_secret


# ============================================================
# ML-KEM.Decaps_internal: Implicit rejection
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(10))
def test_ml_kem_decaps_internal_modified_ciphertext(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)

    d = rng.randbytes(32)
    z = rng.randbytes(32)
    m = rng.randbytes(32)

    ek, dk = ml_kem_keygen_internal(params, d, z)

    shared_secret, c = ml_kem_encaps_internal(params, ek, m)

    bit = rng.randrange(len(c) * 8)
    modified_c = flip_bit(c, bit)

    actual = ml_kem_decaps_internal(params, dk, modified_c)

    # J(z || c) = SHAKE256(z || c, 32).
    expected = shake_256(z + modified_c).digest(32)

    assert modified_c != c
    assert len(actual) == 32
    assert actual == expected
    assert actual != shared_secret


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_internal_ciphertext_boundaries(
    params: ParameterSet,
) -> None:
    d = bytes(range(32))
    z = bytes(range(32, 64))
    m = bytes(32)

    ek, dk = ml_kem_keygen_internal(params, d, z)
    _, c = ml_kem_encaps_internal(params, ek, m)

    c1_size = 32 * params.du * params.k

    # First/last bits of c1 and c2.
    positions = [
        0,
        c1_size * 8 - 1,
        c1_size * 8,
        len(c) * 8 - 1,
    ]

    for bit in positions:
        modified_c = flip_bit(c, bit)

        expected = shake_256(z + modified_c).digest(32)

        assert ml_kem_decaps_internal(params, dk, modified_c) == expected, (
            f"Failed at bit {bit}"
        )


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(10))
def test_ml_kem_decaps_internal_arbitrary_ciphertext(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)

    d = rng.randbytes(32)
    z = rng.randbytes(32)

    _, dk = ml_kem_keygen_internal(params, d, z)

    c = rng.randbytes(params.ciphertext_size)

    actual = ml_kem_decaps_internal(params, dk, c)
    expected = shake_256(z + c).digest(32)

    assert isinstance(actual, bytes)
    assert len(actual) == 32
    assert actual == expected


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("fill", [0x00, 0xFF])
def test_ml_kem_decaps_internal_constant_ciphertext(
    params: ParameterSet,
    fill: int,
) -> None:
    d = bytes(range(32))
    z = bytes(range(32, 64))

    _, dk = ml_kem_keygen_internal(params, d, z)

    c = bytes([fill]) * params.ciphertext_size

    assert ml_kem_decaps_internal(params, dk, c) == shake_256(z + c).digest(32)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_internal_rejection_deterministic(
    params: ParameterSet,
) -> None:
    ek, dk = ml_kem_keygen_internal(params, bytes(32), bytes(32))

    _, c = ml_kem_encaps_internal(params, ek, bytes(32))

    modified_c = flip_bit(c, 0)

    assert ml_kem_decaps_internal(params, dk, modified_c) == ml_kem_decaps_internal(
        params, dk, modified_c
    )


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_internal_rejection_depends_on_z(
    params: ParameterSet,
) -> None:
    d = bytes(range(32))

    z1 = bytes(32)
    z2 = b"\xff" * 32

    ek, dk1 = ml_kem_keygen_internal(params, d, z1)
    _, dk2 = ml_kem_keygen_internal(params, d, z2)

    _, c = ml_kem_encaps_internal(params, ek, bytes(32))

    modified_c = flip_bit(c, 0)

    actual1 = ml_kem_decaps_internal(params, dk1, modified_c)
    actual2 = ml_kem_decaps_internal(params, dk2, modified_c)

    assert actual1 == shake_256(z1 + modified_c).digest(32)

    assert actual2 == shake_256(z2 + modified_c).digest(32)

    assert actual1 != actual2


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_internal_rejection_depends_on_ciphertext(
    params: ParameterSet,
) -> None:
    d = bytes(range(32))
    z = bytes(range(32, 64))

    ek, dk = ml_kem_keygen_internal(params, d, z)
    _, c = ml_kem_encaps_internal(params, ek, bytes(32))

    c1 = flip_bit(c, 0)
    c2 = flip_bit(c, 1)

    actual1 = ml_kem_decaps_internal(params, dk, c1)
    actual2 = ml_kem_decaps_internal(params, dk, c2)

    assert actual1 == shake_256(z + c1).digest(32)
    assert actual2 == shake_256(z + c2).digest(32)
    assert actual1 != actual2


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_internal_wrong_key(
    params: ParameterSet,
) -> None:
    z1 = bytes(32)
    z2 = b"\xff" * 32

    ek1, _ = ml_kem_keygen_internal(params, bytes(32), z1)
    _, dk2 = ml_kem_keygen_internal(params, b"\x01" * 32, z2)

    shared_secret, c = ml_kem_encaps_internal(params, ek1, bytes(32))

    actual = ml_kem_decaps_internal(params, dk2, c)
    expected = shake_256(z2 + c).digest(32)

    assert actual == expected
    assert actual != shared_secret


# ============================================================
# ML-KEM.Decaps_internal: Reference computation
# ============================================================


def reference_ml_kem_decaps_internal(
    params: ParameterSet,
    dk: bytes,
    c: bytes,
) -> bytes:
    """Reference decapsulation using hashlib directly."""
    pke_dk_size = 384 * params.k

    dk_pke = dk[:pke_dk_size]
    ek_pke = dk[pke_dk_size:-64]
    h_ek = dk[-64:-32]
    z = dk[-32:]

    m = kpke_decrypt(params, dk_pke, c)

    digest = sha3_512(m + h_ek).digest()
    shared_secret = digest[:32]
    r = digest[32:]

    fallback_secret = shake_256(z + c).digest(32)

    c_prime = kpke_encrypt(params, ek_pke, m, r)

    if c == c_prime:
        return shared_secret

    return fallback_secret


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("modified", [False, True])
def test_ml_kem_decaps_internal_reference(
    params: ParameterSet,
    seed: int,
    modified: bool,
) -> None:
    rng = Random(seed)

    d = rng.randbytes(32)
    z = rng.randbytes(32)
    m = rng.randbytes(32)

    ek, dk = ml_kem_keygen_internal(params, d, z)
    _, c = ml_kem_encaps_internal(params, ek, m)

    if modified:
        c = flip_bit(c, rng.randrange(len(c) * 8))

    actual = ml_kem_decaps_internal(params, dk, c)
    expected = reference_ml_kem_decaps_internal(params, dk, c)

    assert actual == expected


# ============================================================
# ML-KEM.Decaps_internal: Control flow
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("modified", [False, True])
def test_ml_kem_decaps_internal_always_computes_fallback(
    params: ParameterSet,
    modified: bool,
) -> None:
    d = bytes(range(32))
    z = bytes(range(32, 64))

    ek, dk = ml_kem_keygen_internal(params, d, z)

    shared_secret, c = ml_kem_encaps_internal(params, ek, bytes(32))

    if modified:
        c = flip_bit(c, 0)

    fallback_secret = shake_256(z + c).digest(32)

    with patch(
        "ml_kem.kem.j",
        return_value=fallback_secret,
    ) as mock_j:
        actual = ml_kem_decaps_internal(params, dk, c)

        # J must be evaluated regardless of the result.
        mock_j.assert_called_once_with(z + c)

    if modified:
        assert actual == fallback_secret
    else:
        assert actual == shared_secret
