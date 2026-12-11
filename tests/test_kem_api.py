from dataclasses import replace
from hashlib import shake_256
from random import Random
from typing import Any
from unittest.mock import patch

import pytest

from ml_kem.encoding import byte_encode
from ml_kem.kem import (
    ml_kem_decaps,
    ml_kem_decaps_internal,
    ml_kem_encaps,
    ml_kem_encaps_internal,
    ml_kem_keygen,
    ml_kem_keygen_internal,
    validate_decapsulation_input,
    validate_encapsulation_key,
)
from ml_kem.params import (
    ML_KEM_512,
    ML_KEM_768,
    ML_KEM_1024,
    N,
    ParameterSet,
    Q,
    validate_parameter_set,
)

PARAMETER_SETS = [
    ML_KEM_512,
    ML_KEM_768,
    ML_KEM_1024,
]

INVALID_PARAMETER_SETS = [
    replace(ML_KEM_768, k=1),
    replace(ML_KEM_768, k=5),
    replace(ML_KEM_768, eta1=3),
    replace(ML_KEM_768, eta2=3),
    replace(ML_KEM_768, du=11),
    replace(ML_KEM_768, dv=5),
]

INVALID_TYPES: list[Any] = [
    None,
    123,
    "invalid",
    [],
    bytearray(),
    memoryview(b""),
]


# ============================================================
# Helper functions
# ============================================================


def flip_bit(data: bytes, bit: int) -> bytes:
    """Flip a single bit in a byte array."""
    result = bytearray(data)
    result[bit // 8] ^= 1 << (bit % 8)
    return bytes(result)


def generate_test_keypair(
    params: ParameterSet,
) -> tuple[bytes, bytes]:
    """Generate a deterministic key pair for testing."""
    return ml_kem_keygen_internal(
        params,
        bytes(range(32)),
        bytes(range(32, 64)),
    )


def generate_test_ciphertext(
    params: ParameterSet,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Return ek, dk, shared secret, and ciphertext."""
    ek, dk = generate_test_keypair(params)

    shared_secret, c = ml_kem_encaps_internal(params, ek, bytes(32))

    return ek, dk, shared_secret, c


def encode_raw_polynomial(
    coefficients: list[int],
) -> bytes:
    """Encode raw 12-bit coefficients without reduction modulo Q."""
    value = sum(coefficient << (12 * i) for i, coefficient in enumerate(coefficients))

    return value.to_bytes(384, "little")


# ============================================================
# Parameter set validation
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_parameter_set_valid(
    params: ParameterSet,
) -> None:
    validate_parameter_set(params)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_parameter_set_equivalent_instance(
    params: ParameterSet,
) -> None:
    copied = replace(params)

    assert copied == params
    assert copied is not params

    validate_parameter_set(copied)


@pytest.mark.parametrize("params", INVALID_PARAMETER_SETS)
def test_validate_parameter_set_invalid(
    params: ParameterSet,
) -> None:
    with pytest.raises(ValueError):
        validate_parameter_set(params)


@pytest.mark.parametrize("params", INVALID_PARAMETER_SETS)
def test_ml_kem_keygen_invalid_parameter_set(
    params: ParameterSet,
) -> None:
    with (
        patch("ml_kem.kem.token_bytes") as mock_rng,
        patch("ml_kem.kem.ml_kem_keygen_internal") as mock_internal,
    ):
        with pytest.raises(ValueError):
            ml_kem_keygen(params)

        mock_rng.assert_not_called()
        mock_internal.assert_not_called()


@pytest.mark.parametrize("params", INVALID_PARAMETER_SETS)
def test_ml_kem_encaps_invalid_parameter_set(
    params: ParameterSet,
) -> None:
    with (
        patch("ml_kem.kem.validate_encapsulation_key") as mock_validate,
        patch("ml_kem.kem.token_bytes") as mock_rng,
        patch("ml_kem.kem.ml_kem_encaps_internal") as mock_internal,
    ):
        with pytest.raises(ValueError):
            ml_kem_encaps(params, b"")

        mock_validate.assert_not_called()
        mock_rng.assert_not_called()
        mock_internal.assert_not_called()


@pytest.mark.parametrize("params", INVALID_PARAMETER_SETS)
def test_ml_kem_decaps_invalid_parameter_set(
    params: ParameterSet,
) -> None:
    with (
        patch("ml_kem.kem.validate_decapsulation_input") as mock_validate,
        patch("ml_kem.kem.ml_kem_decaps_internal") as mock_internal,
    ):
        with pytest.raises(ValueError):
            ml_kem_decaps(params, b"", b"")

        mock_validate.assert_not_called()
        mock_internal.assert_not_called()


# ============================================================
# ML-KEM.KeyGen: Algorithm 19
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_keygen_size(
    params: ParameterSet,
) -> None:
    ek, dk = ml_kem_keygen(params)

    assert isinstance(ek, bytes)
    assert isinstance(dk, bytes)

    assert len(ek) == params.encapsulation_key_size
    assert len(dk) == params.decapsulation_key_size


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_keygen_randomness(
    params: ParameterSet,
) -> None:
    ek1, dk1 = ml_kem_keygen(params)
    ek2, dk2 = ml_kem_keygen(params)

    assert ek1 != ek2
    assert dk1 != dk2


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_keygen_reference(
    params: ParameterSet,
) -> None:
    d = bytes(range(32))
    z = bytes(range(32, 64))

    with patch(
        "ml_kem.kem.token_bytes",
        side_effect=[d, z],
    ) as mock_rng:
        actual = ml_kem_keygen(params)

        assert mock_rng.call_count == 2
        assert mock_rng.call_args_list[0].args == (32,)
        assert mock_rng.call_args_list[1].args == (32,)

    expected = ml_kem_keygen_internal(params, d, z)

    assert actual == expected


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("failure_at", [0, 1])
def test_ml_kem_keygen_rng_failure(
    params: ParameterSet,
    failure_at: int,
) -> None:
    side_effect: list[bytes | Exception] = [
        bytes(32),
        bytes(32),
    ]

    side_effect[failure_at] = OSError("RNG failure")

    with (
        patch(
            "ml_kem.kem.token_bytes",
            side_effect=side_effect,
        ) as mock_rng,
        patch("ml_kem.kem.ml_kem_keygen_internal") as mock_internal,
    ):
        with pytest.raises(OSError, match="RNG failure"):
            ml_kem_keygen(params)

        assert mock_rng.call_count == failure_at + 1
        mock_internal.assert_not_called()


# ============================================================
# Encapsulation key: Type and size checks
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_encapsulation_key_valid(
    params: ParameterSet,
) -> None:
    ek, _ = generate_test_keypair(params)

    validate_encapsulation_key(params, ek)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("value", INVALID_TYPES)
def test_validate_encapsulation_key_invalid_type(
    params: ParameterSet,
    value: Any,
) -> None:
    with pytest.raises(ValueError):
        validate_encapsulation_key(params, value)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_encapsulation_key_bytearray(
    params: ParameterSet,
) -> None:
    ek, _ = generate_test_keypair(params)

    # Even a bytearray of the correct length is rejected.
    value: Any = bytearray(ek)

    with pytest.raises(ValueError):
        validate_encapsulation_key(params, value)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("offset", [-32, -1, 1, 32])
def test_validate_encapsulation_key_invalid_size(
    params: ParameterSet,
    offset: int,
) -> None:
    ek = bytes(params.encapsulation_key_size + offset)

    with pytest.raises(ValueError):
        validate_encapsulation_key(params, ek)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_encapsulation_key_empty(
    params: ParameterSet,
) -> None:
    with pytest.raises(ValueError):
        validate_encapsulation_key(params, b"")


# ============================================================
# Encapsulation key: Modulus check
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("coefficient", [0, 1, Q - 2, Q - 1])
def test_validate_encapsulation_key_canonical_coefficients(
    params: ParameterSet,
    coefficient: int,
) -> None:
    polynomial = encode_raw_polynomial([coefficient] * N)

    rho = bytes(32)
    ek = polynomial * params.k + rho

    validate_encapsulation_key(params, ek)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("coefficient", [Q, Q + 1, 4095])
def test_validate_encapsulation_key_noncanonical_coefficients(
    params: ParameterSet,
    coefficient: int,
) -> None:
    # Test every polynomial independently.
    for polynomial_index in range(params.k):
        polynomials = [bytes(384)] * params.k

        coefficients = [0] * N
        coefficients[0] = coefficient

        polynomials[polynomial_index] = encode_raw_polynomial(coefficients)

        ek = b"".join(polynomials) + bytes(32)

        with pytest.raises(ValueError, match="Non-canonical"):
            validate_encapsulation_key(params, ek)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("coefficient_index", [0, 1, 127, 128, 254, 255])
def test_validate_encapsulation_key_noncanonical_positions(
    params: ParameterSet,
    coefficient_index: int,
) -> None:
    # Test coefficient positions in every polynomial.
    for polynomial_index in range(params.k):
        polynomials = [bytes(384)] * params.k

        coefficients = [0] * N
        coefficients[coefficient_index] = Q

        polynomials[polynomial_index] = encode_raw_polynomial(coefficients)

        ek = b"".join(polynomials) + bytes(32)

        with pytest.raises(ValueError):
            validate_encapsulation_key(params, ek)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_encapsulation_key_all_noncanonical_values(
    params: ParameterSet,
) -> None:
    # Exhaustively test all invalid 12-bit coefficients.
    for coefficient in range(Q, 1 << 12):
        coefficients = [0] * N
        coefficients[-1] = coefficient

        polynomial = encode_raw_polynomial(coefficients)

        # Put the invalid coefficient in the last polynomial.
        ek = bytes(384 * (params.k - 1)) + polynomial + bytes(32)

        with pytest.raises(ValueError):
            validate_encapsulation_key(params, ek)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("rho_byte", [0x00, 0x01, 0xAA, 0xFF])
def test_validate_encapsulation_key_rho_not_checked(
    params: ParameterSet,
    rho_byte: int,
) -> None:
    polynomial = byte_encode(12, [Q - 1] * N)

    rho = bytes([rho_byte]) * 32

    ek = polynomial * params.k + rho

    # rho is not subject to the modulus check.
    validate_encapsulation_key(params, ek)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_encapsulation_key_zero_key(
    params: ParameterSet,
) -> None:
    # A structurally valid key need not be generated by KeyGen.
    ek = bytes(params.encapsulation_key_size)

    validate_encapsulation_key(params, ek)


# ============================================================
# ML-KEM.Encaps: Algorithm 20
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_size(
    params: ParameterSet,
) -> None:
    ek, _ = generate_test_keypair(params)

    shared_secret, c = ml_kem_encaps(params, ek)

    assert isinstance(shared_secret, bytes)
    assert isinstance(c, bytes)

    assert len(shared_secret) == 32
    assert len(c) == params.ciphertext_size


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_randomness(
    params: ParameterSet,
) -> None:
    ek, _ = generate_test_keypair(params)

    shared_secret1, c1 = ml_kem_encaps(params, ek)
    shared_secret2, c2 = ml_kem_encaps(params, ek)

    assert shared_secret1 != shared_secret2
    assert c1 != c2


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_reference(
    params: ParameterSet,
) -> None:
    ek, _ = generate_test_keypair(params)

    m = bytes(range(32))

    with patch(
        "ml_kem.kem.token_bytes",
        return_value=m,
    ) as mock_rng:
        actual = ml_kem_encaps(params, ek)

        mock_rng.assert_called_once_with(32)

    expected = ml_kem_encaps_internal(params, ek, m)

    assert actual == expected


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_rng_failure(
    params: ParameterSet,
) -> None:
    ek, _ = generate_test_keypair(params)

    with (
        patch(
            "ml_kem.kem.token_bytes",
            side_effect=OSError("RNG failure"),
        ) as mock_rng,
        patch("ml_kem.kem.ml_kem_encaps_internal") as mock_internal,
    ):
        with pytest.raises(OSError, match="RNG failure"):
            ml_kem_encaps(params, ek)

        mock_rng.assert_called_once_with(32)
        mock_internal.assert_not_called()


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_invalid_key_size(
    params: ParameterSet,
) -> None:
    ek = bytes(params.encapsulation_key_size - 1)

    with (
        patch("ml_kem.kem.token_bytes") as mock_rng,
        patch("ml_kem.kem.ml_kem_encaps_internal") as mock_internal,
    ):
        with pytest.raises(ValueError):
            ml_kem_encaps(params, ek)

        mock_rng.assert_not_called()
        mock_internal.assert_not_called()


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_encaps_noncanonical_key(
    params: ParameterSet,
) -> None:
    polynomial = encode_raw_polynomial([Q] * N)

    ek = polynomial * params.k + bytes(32)

    with (
        patch("ml_kem.kem.token_bytes") as mock_rng,
        patch("ml_kem.kem.ml_kem_encaps_internal") as mock_internal,
    ):
        with pytest.raises(ValueError):
            ml_kem_encaps(params, ek)

        mock_rng.assert_not_called()
        mock_internal.assert_not_called()


# ============================================================
# Decapsulation input: Type and size checks
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_decapsulation_input_valid(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    validate_decapsulation_input(params, dk, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("value", INVALID_TYPES)
def test_validate_decapsulation_input_invalid_ciphertext_type(
    params: ParameterSet,
    value: Any,
) -> None:
    _, dk = generate_test_keypair(params)

    with pytest.raises(ValueError):
        validate_decapsulation_input(params, dk, value)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("value", INVALID_TYPES)
def test_validate_decapsulation_input_invalid_key_type(
    params: ParameterSet,
    value: Any,
) -> None:
    c = bytes(params.ciphertext_size)

    with pytest.raises(ValueError):
        validate_decapsulation_input(params, value, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_decapsulation_input_bytearray_ciphertext(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    value: Any = bytearray(c)

    with pytest.raises(ValueError):
        validate_decapsulation_input(params, dk, value)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_decapsulation_input_bytearray_key(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    value: Any = bytearray(dk)

    with pytest.raises(ValueError):
        validate_decapsulation_input(params, value, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("offset", [-32, -1, 1, 32])
def test_validate_decapsulation_input_invalid_ciphertext_size(
    params: ParameterSet,
    offset: int,
) -> None:
    _, dk = generate_test_keypair(params)

    c = bytes(params.ciphertext_size + offset)

    with pytest.raises(ValueError, match="Invalid ciphertext"):
        validate_decapsulation_input(params, dk, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("offset", [-32, -1, 1, 32])
def test_validate_decapsulation_input_invalid_key_size(
    params: ParameterSet,
    offset: int,
) -> None:
    dk = bytes(params.decapsulation_key_size + offset)
    c = bytes(params.ciphertext_size)

    with pytest.raises(ValueError, match="Invalid decapsulation key"):
        validate_decapsulation_input(params, dk, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_decapsulation_input_empty_ciphertext(
    params: ParameterSet,
) -> None:
    _, dk = generate_test_keypair(params)

    with pytest.raises(ValueError):
        validate_decapsulation_input(params, dk, b"")


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_decapsulation_input_empty_key(
    params: ParameterSet,
) -> None:
    c = bytes(params.ciphertext_size)

    with pytest.raises(ValueError):
        validate_decapsulation_input(params, b"", c)


# ============================================================
# Decapsulation input: Hash check
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_decapsulation_input_modified_ek(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    ek_start = 384 * params.k
    ek_end = 768 * params.k + 32

    positions = [
        ek_start,
        ek_start + 1,
        ek_end - 33,
        ek_end - 32,
        ek_end - 1,
    ]

    for position in positions:
        modified_dk = flip_bit(dk, position * 8)

        with pytest.raises(ValueError, match="hash mismatch"):
            validate_decapsulation_input(params, modified_dk, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_decapsulation_input_modified_hash(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    hash_start = 768 * params.k + 32

    # Test every byte of the stored hash.
    for offset in range(32):
        modified_dk = flip_bit(dk, (hash_start + offset) * 8)

        with pytest.raises(ValueError, match="hash mismatch"):
            validate_decapsulation_input(params, modified_dk, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_decapsulation_input_modified_z(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    modified_dk = flip_bit(dk, len(dk) * 8 - 1)

    # z is outside the scope of the hash check.
    validate_decapsulation_input(params, modified_dk, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_validate_decapsulation_input_modified_dk_pke(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    modified_dk = flip_bit(dk, 0)

    # The hash check does not authenticate dk_pke.
    validate_decapsulation_input(params, modified_dk, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("fill", [0x00, 0xFF])
def test_validate_decapsulation_input_arbitrary_ciphertext(
    params: ParameterSet,
    fill: int,
) -> None:
    _, dk = generate_test_keypair(params)

    c = bytes([fill]) * params.ciphertext_size

    # Ciphertext validation checks type and size only.
    validate_decapsulation_input(params, dk, c)


# ============================================================
# ML-KEM.Decaps: Algorithm 21
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_reference(
    params: ParameterSet,
) -> None:
    _, dk, shared_secret, c = generate_test_ciphertext(params)

    actual = ml_kem_decaps(params, dk, c)
    expected = ml_kem_decaps_internal(params, dk, c)

    assert actual == expected == shared_secret


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_deterministic(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    assert ml_kem_decaps(params, dk, c) == ml_kem_decaps(params, dk, c)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_no_randomness(
    params: ParameterSet,
) -> None:
    _, dk, shared_secret, c = generate_test_ciphertext(params)

    with patch("ml_kem.kem.token_bytes") as mock_rng:
        actual = ml_kem_decaps(params, dk, c)

        mock_rng.assert_not_called()

    assert actual == shared_secret


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_invalid_ciphertext(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    with patch("ml_kem.kem.ml_kem_decaps_internal") as mock_internal:
        with pytest.raises(ValueError):
            ml_kem_decaps(params, dk, c[:-1])

        mock_internal.assert_not_called()


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_invalid_key_size(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    with patch("ml_kem.kem.ml_kem_decaps_internal") as mock_internal:
        with pytest.raises(ValueError):
            ml_kem_decaps(params, dk[:-1], c)

        mock_internal.assert_not_called()


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_decaps_invalid_key_hash(
    params: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(params)

    hash_start = 768 * params.k + 32
    modified_dk = flip_bit(dk, hash_start * 8)

    with patch("ml_kem.kem.ml_kem_decaps_internal") as mock_internal:
        with pytest.raises(ValueError, match="hash mismatch"):
            ml_kem_decaps(params, modified_dk, c)

        mock_internal.assert_not_called()


# ============================================================
# Public API: Implicit rejection
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
def test_ml_kem_decaps_implicit_rejection(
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

    # The modified ciphertext must pass the input checks.
    validate_decapsulation_input(params, dk, modified_c)

    # Decaps must return the fallback secret, not raise.
    actual = ml_kem_decaps(params, dk, modified_c)
    expected = shake_256(z + modified_c).digest(32)

    assert len(actual) == 32
    assert actual == expected
    assert actual != shared_secret


# ============================================================
# Public API: Parameter set mismatch
# ============================================================


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (source, target)
        for source in PARAMETER_SETS
        for target in PARAMETER_SETS
        if source != target
    ],
)
def test_ml_kem_encaps_parameter_set_mismatch(
    source: ParameterSet,
    target: ParameterSet,
) -> None:
    ek, _ = generate_test_keypair(source)

    with pytest.raises(ValueError):
        ml_kem_encaps(target, ek)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (source, target)
        for source in PARAMETER_SETS
        for target in PARAMETER_SETS
        if source != target
    ],
)
def test_ml_kem_decaps_parameter_set_mismatch(
    source: ParameterSet,
    target: ParameterSet,
) -> None:
    _, dk, _, c = generate_test_ciphertext(source)

    with pytest.raises(ValueError):
        ml_kem_decaps(target, dk, c)


# ============================================================
# Public API: End-to-end key establishment
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("_iteration", range(10))
def test_ml_kem_api_roundtrip(
    params: ParameterSet,
    _iteration: int,
) -> None:
    ek, dk = ml_kem_keygen(params)

    bob_secret, c = ml_kem_encaps(params, ek)

    alice_secret = ml_kem_decaps(params, dk, c)

    assert len(ek) == params.encapsulation_key_size
    assert len(dk) == params.decapsulation_key_size
    assert len(c) == params.ciphertext_size

    assert len(alice_secret) == 32
    assert len(bob_secret) == 32

    assert alice_secret == bob_secret


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_ml_kem_api_multiple_encapsulations(
    params: ParameterSet,
) -> None:
    ek, dk = ml_kem_keygen(params)

    secrets: set[bytes] = set()
    ciphertexts: set[bytes] = set()

    for _ in range(10):
        shared_secret, c = ml_kem_encaps(params, ek)

        assert ml_kem_decaps(params, dk, c) == shared_secret

        secrets.add(shared_secret)
        ciphertexts.add(c)

    assert len(secrets) == 10
    assert len(ciphertexts) == 10
