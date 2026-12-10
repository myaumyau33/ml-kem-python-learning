from hashlib import sha3_512
from random import Random

import pytest

from ml_kem.encoding import byte_decode, byte_encode, compress, decompress
from ml_kem.kpke import kpke_decrypt, kpke_encrypt, kpke_keygen
from ml_kem.module import NttMatrix, NttVector, ntt_matvec_mul
from ml_kem.ntt import inv_ntt, ntt
from ml_kem.params import (
    ML_KEM_512,
    ML_KEM_768,
    ML_KEM_1024,
    N,
    ParameterSet,
    Q,
)
from ml_kem.polynomial import (
    NttPolynomial,
    Polynomial,
    poly_add,
    poly_mul,
    poly_sub,
)
from ml_kem.primitives import prf
from ml_kem.sampling import sample_ntt, sample_poly_cbd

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
    b"Hello, ML-KEM!".ljust(32, b"\x00"),
]


# ============================================================
# Helper functions
# ============================================================


def decode_ntt_vector(data: bytes, k: int) -> NttVector:
    return NttVector(
        [
            NttPolynomial(byte_decode(12, data[384 * i : 384 * (i + 1)]))
            for i in range(k)
        ]
    )


def reference_kpke_encrypt(
    params: ParameterSet,
    ek: bytes,
    m: bytes,
    r: bytes,
) -> bytes:
    """Reference encryption using schoolbook polynomial multiplication."""
    k = params.k
    eta1 = params.eta1
    eta2 = params.eta2
    du = params.du
    dv = params.dv

    rho = ek[-32:]

    # Restore the public matrix in the polynomial domain.
    a = [[inv_ntt(sample_ntt(rho + bytes([j, i]))) for j in range(k)] for i in range(k)]

    # Restore the public vector.
    t = [inv_ntt(p) for p in decode_ntt_vector(ek[:-32], k)]

    # Sample the ephemeral secret and noise.
    y = [sample_poly_cbd(eta1, prf(eta1, r, i)) for i in range(k)]

    e1 = [sample_poly_cbd(eta2, prf(eta2, r, k + i)) for i in range(k)]

    e2 = sample_poly_cbd(
        eta2,
        prf(eta2, r, 2 * k),
    )

    # u = A^T y + e1
    u: list[Polynomial] = []

    for i in range(k):
        acc = Polynomial([0] * N)

        for j in range(k):
            acc = poly_add(
                acc,
                poly_mul(a[j][i], y[j]),
            )

        u.append(poly_add(acc, e1[i]))

    # Convert the message into a polynomial.
    mu = Polynomial([((Q + 1) // 2) * bit for bit in byte_decode(1, m)])

    # v = t^T y + e2 + mu
    v = Polynomial([0] * N)

    for i in range(k):
        v = poly_add(v, poly_mul(t[i], y[i]))

    v = poly_add(poly_add(v, e2), mu)

    # Compress and serialize the ciphertext.
    c1 = b"".join(byte_encode(du, [compress(du, x) for x in p]) for p in u)

    c2 = byte_encode(
        dv,
        [compress(dv, x) for x in v],
    )

    return c1 + c2


def reference_kpke_decrypt(
    params: ParameterSet,
    dk: bytes,
    c: bytes,
) -> bytes:
    """Reference decryption using schoolbook polynomial multiplication."""
    k = params.k
    du = params.du
    dv = params.dv

    u_size = 32 * du

    # Restore the secret vector in the polynomial domain.
    s = [inv_ntt(p) for p in decode_ntt_vector(dk, k)]

    # Decode and decompress the ciphertext.
    u = [
        Polynomial(
            [
                decompress(du, x)
                for x in byte_decode(
                    du,
                    c[u_size * i : u_size * (i + 1)],
                )
            ]
        )
        for i in range(k)
    ]

    v = Polynomial([decompress(dv, x) for x in byte_decode(dv, c[u_size * k :])])

    # Compute s^T u.
    acc = Polynomial([0] * N)

    for i in range(k):
        acc = poly_add(
            acc,
            poly_mul(s[i], u[i]),
        )

    # w = v - s^T u
    w = poly_sub(v, acc)

    # Equivalent to Compress_1 for q = 3329.
    bits = [int(833 <= x < 2497) for x in w]

    return byte_encode(1, bits)


# ============================================================
# K-PKE.KeyGen: Basic properties
# ============================================================


@pytest.mark.parametrize(
    ("params", "ek_size", "dk_size"),
    [
        (ML_KEM_512, 800, 768),
        (ML_KEM_768, 1184, 1152),
        (ML_KEM_1024, 1568, 1536),
    ],
)
def test_kpke_keygen_size(
    params: ParameterSet,
    ek_size: int,
    dk_size: int,
) -> None:
    ek, dk = kpke_keygen(params, bytes(32))

    assert isinstance(ek, bytes)
    assert isinstance(dk, bytes)
    assert len(ek) == ek_size
    assert len(dk) == dk_size


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_keygen_deterministic(
    params: ParameterSet,
) -> None:
    d = bytes(range(32))

    assert kpke_keygen(params, d) == kpke_keygen(params, d)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_keygen_different_seeds(
    params: ParameterSet,
) -> None:
    ek1, dk1 = kpke_keygen(params, bytes(32))
    ek2, dk2 = kpke_keygen(params, b"\x01" * 32)

    assert ek1 != ek2
    assert dk1 != dk2


def test_kpke_keygen_different_parameter_sets() -> None:
    d = bytes(32)

    seeds = [kpke_keygen(params, d)[0][-32:] for params in PARAMETER_SETS]

    assert len(set(seeds)) == 3


# ============================================================
# K-PKE.KeyGen: Key structure
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_kpke_keygen_public_seed(
    params: ParameterSet,
    seed: int,
) -> None:
    d = Random(seed).randbytes(32)

    ek, _ = kpke_keygen(params, d)

    expected_rho = sha3_512(d + bytes([params.k])).digest()[:32]

    assert ek[-32:] == expected_rho


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_keygen_canonical_encoding(
    params: ParameterSet,
) -> None:
    ek, dk = kpke_keygen(params, bytes(32))

    t_hat = decode_ntt_vector(ek[:-32], params.k)
    s_hat = decode_ntt_vector(dk, params.k)

    assert len(t_hat) == params.k
    assert len(s_hat) == params.k

    for p in t_hat + s_hat:
        assert len(p) == N
        assert all(0 <= x < Q for x in p)

    assert b"".join(byte_encode(12, p) for p in t_hat) == ek[:-32]

    assert b"".join(byte_encode(12, p) for p in s_hat) == dk


# ============================================================
# K-PKE.KeyGen: Secret vector
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
def test_kpke_keygen_secret_range(
    params: ParameterSet,
    seed: int,
) -> None:
    d = Random(seed).randbytes(32)

    _, dk = kpke_keygen(params, d)

    s_hat = decode_ntt_vector(dk, params.k)

    for p in s_hat:
        s = inv_ntt(p)

        assert all(0 <= x <= params.eta1 or Q - params.eta1 <= x < Q for x in s)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
def test_kpke_keygen_secret_sampling(
    params: ParameterSet,
    seed: int,
) -> None:
    d = Random(seed).randbytes(32)

    _, dk = kpke_keygen(params, d)

    sigma = sha3_512(d + bytes([params.k])).digest()[32:]

    s_hat = decode_ntt_vector(dk, params.k)

    for i in range(params.k):
        expected = sample_poly_cbd(
            params.eta1,
            prf(params.eta1, sigma, i),
        )

        assert inv_ntt(s_hat[i]) == expected


# ============================================================
# K-PKE.KeyGen: Module-LWE relation
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
def test_kpke_keygen_lwe_relation(
    params: ParameterSet,
    seed: int,
) -> None:
    d = Random(seed).randbytes(32)

    ek, dk = kpke_keygen(params, d)

    k = params.k
    rho = ek[-32:]

    t_hat = decode_ntt_vector(ek[:-32], k)
    s_hat = decode_ntt_vector(dk, k)

    a_hat = NttMatrix(
        [[sample_ntt(rho + bytes([j, i])) for j in range(k)] for i in range(k)]
    )

    as_hat = ntt_matvec_mul(a_hat, s_hat)

    for i in range(k):
        t = inv_ntt(t_hat[i])
        a_s = inv_ntt(as_hat[i])

        e = poly_sub(t, a_s)

        assert all(0 <= x <= params.eta1 or Q - params.eta1 <= x < Q for x in e)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
def test_kpke_keygen_error_sampling(
    params: ParameterSet,
    seed: int,
) -> None:
    d = Random(seed).randbytes(32)

    ek, dk = kpke_keygen(params, d)

    k = params.k
    eta1 = params.eta1

    rho = ek[-32:]
    sigma = sha3_512(d + bytes([k])).digest()[32:]

    t_hat = decode_ntt_vector(ek[:-32], k)
    s_hat = decode_ntt_vector(dk, k)

    a_hat = NttMatrix(
        [[sample_ntt(rho + bytes([j, i])) for j in range(k)] for i in range(k)]
    )

    as_hat = ntt_matvec_mul(a_hat, s_hat)

    for i in range(k):
        actual = poly_sub(
            inv_ntt(t_hat[i]),
            inv_ntt(as_hat[i]),
        )

        expected = sample_poly_cbd(
            eta1,
            prf(eta1, sigma, k + i),
        )

        assert actual == expected


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_keygen_schoolbook_reference(
    params: ParameterSet,
) -> None:
    d = bytes(range(32))
    k = params.k
    eta1 = params.eta1

    ek, dk = kpke_keygen(params, d)

    digest = sha3_512(d + bytes([k])).digest()
    rho, sigma = digest[:32], digest[32:]

    # Restore the public matrix in the polynomial domain.
    a = [[inv_ntt(sample_ntt(rho + bytes([j, i]))) for j in range(k)] for i in range(k)]

    s = [
        sample_poly_cbd(
            eta1,
            prf(eta1, sigma, i),
        )
        for i in range(k)
    ]

    e = [
        sample_poly_cbd(
            eta1,
            prf(eta1, sigma, k + i),
        )
        for i in range(k)
    ]

    # Compute t = As + e without NTT multiplication.
    t: list[Polynomial] = []

    for i in range(k):
        acc = Polynomial([0] * N)

        for j in range(k):
            acc = poly_add(
                acc,
                poly_mul(a[i][j], s[j]),
            )

        t.append(poly_add(acc, e[i]))

    expected_ek = b"".join(byte_encode(12, ntt(p)) for p in t) + rho

    expected_dk = b"".join(byte_encode(12, ntt(p)) for p in s)

    assert ek == expected_ek
    assert dk == expected_dk


# ============================================================
# K-PKE.Encrypt: Basic properties
# ============================================================


@pytest.mark.parametrize(
    ("params", "expected_size"),
    [
        (ML_KEM_512, 768),
        (ML_KEM_768, 1088),
        (ML_KEM_1024, 1568),
    ],
)
def test_kpke_encrypt_size(
    params: ParameterSet,
    expected_size: int,
) -> None:
    ek, _ = kpke_keygen(params, bytes(32))

    c = kpke_encrypt(params, ek, bytes(32), bytes(32))

    assert isinstance(c, bytes)
    assert len(c) == expected_size
    assert len(c) == params.ciphertext_size


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_encrypt_deterministic(
    params: ParameterSet,
) -> None:
    ek, _ = kpke_keygen(params, bytes(range(32)))
    m = bytes(range(32))
    r = bytes(range(32, 64))

    assert kpke_encrypt(params, ek, m, r) == kpke_encrypt(params, ek, m, r)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_encrypt_different_randomness(
    params: ParameterSet,
) -> None:
    ek, _ = kpke_keygen(params, bytes(32))
    m = bytes(32)

    c1 = kpke_encrypt(params, ek, m, bytes(32))
    c2 = kpke_encrypt(params, ek, m, b"\x01" * 32)

    assert c1 != c2


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_encrypt_different_messages(
    params: ParameterSet,
) -> None:
    ek, _ = kpke_keygen(params, bytes(32))
    r = bytes(32)

    c1 = kpke_encrypt(params, ek, bytes(32), r)
    c2 = kpke_encrypt(params, ek, b"\xff" * 32, r)

    offset = 32 * params.du * params.k

    # u does not depend on the message.
    assert c1[:offset] == c2[:offset]

    # v depends on the message.
    assert c1[offset:] != c2[offset:]


# ============================================================
# K-PKE: Encryption/decryption roundtrip
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("m", MESSAGES)
def test_kpke_roundtrip(
    params: ParameterSet,
    m: bytes,
) -> None:
    d = bytes(range(32))
    r = bytes(range(32, 64))

    ek, dk = kpke_keygen(params, d)
    c = kpke_encrypt(params, ek, m, r)
    recovered = kpke_decrypt(params, dk, c)

    assert isinstance(recovered, bytes)
    assert len(recovered) == 32
    assert recovered == m


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(30))
def test_kpke_random_roundtrip(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)

    d = rng.randbytes(32)
    r = rng.randbytes(32)
    m = rng.randbytes(32)

    ek, dk = kpke_keygen(params, d)
    c = kpke_encrypt(params, ek, m, r)

    assert kpke_decrypt(params, dk, c) == m


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_single_bit_roundtrip(
    params: ParameterSet,
) -> None:
    ek, dk = kpke_keygen(params, bytes(32))
    rng = Random(0)

    for bit in range(256):
        m = (1 << bit).to_bytes(32, "little")
        r = rng.randbytes(32)

        c = kpke_encrypt(params, ek, m, r)
        recovered = kpke_decrypt(params, dk, c)

        assert recovered == m, f"Failed at bit {bit}"


# ============================================================
# K-PKE.Decrypt: Boundary conditions
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_decrypt_zero_ciphertext(
    params: ParameterSet,
) -> None:
    dk = bytes(384 * params.k)
    c = bytes(params.ciphertext_size)

    assert kpke_decrypt(params, dk, c) == bytes(32)


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("m", MESSAGES)
def test_kpke_decrypt_message_encoding(
    params: ParameterSet,
    m: bytes,
) -> None:
    k = params.k
    du = params.du
    dv = params.dv

    dk = bytes(384 * k)
    c1 = bytes(32 * du * k)

    bits = byte_decode(1, m)

    # Encode message bits directly in the compressed v.
    c2 = byte_encode(
        dv,
        [bit * (1 << (dv - 1)) for bit in bits],
    )

    assert kpke_decrypt(params, dk, c1 + c2) == m


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_kpke_decrypt_all_compressed_values(
    params: ParameterSet,
) -> None:
    k = params.k
    du = params.du
    dv = params.dv

    dk = bytes(384 * k)
    c1 = bytes(32 * du * k)

    modulus = 1 << dv

    for value in range(modulus):
        c2 = byte_encode(dv, [value] * N)

        # Reference decompression with integer rounding.
        decoded = (Q * value + modulus // 2) // modulus

        # Equivalent to Compress_1 for q = 3329.
        expected_bit = int(833 <= decoded < 2497)
        expected = bytes([255 * expected_bit]) * 32

        assert kpke_decrypt(params, dk, c1 + c2) == expected, (
            f"dv={dv}, value={value}, decoded={decoded}"
        )


# ============================================================
# K-PKE.Encrypt: Schoolbook reference
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(3))
def test_kpke_encrypt_reference(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)

    d = rng.randbytes(32)
    m = rng.randbytes(32)
    r = rng.randbytes(32)

    ek, _ = kpke_keygen(params, d)

    actual = kpke_encrypt(params, ek, m, r)
    expected = reference_kpke_encrypt(params, ek, m, r)

    assert actual == expected


# ============================================================
# K-PKE.Decrypt: Schoolbook reference
# ============================================================


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(3))
def test_kpke_decrypt_reference(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)

    d = rng.randbytes(32)
    r = rng.randbytes(32)
    m = rng.randbytes(32)

    ek, dk = kpke_keygen(params, d)
    c = kpke_encrypt(params, ek, m, r)

    actual = kpke_decrypt(params, dk, c)
    expected = reference_kpke_decrypt(params, dk, c)

    assert actual == expected == m


@pytest.mark.parametrize("params", PARAMETER_SETS)
@pytest.mark.parametrize("seed", range(5))
def test_kpke_decrypt_arbitrary_ciphertext(
    params: ParameterSet,
    seed: int,
) -> None:
    rng = Random(seed)

    _, dk = kpke_keygen(params, rng.randbytes(32))
    c = rng.randbytes(params.ciphertext_size)

    actual = kpke_decrypt(params, dk, c)
    expected = reference_kpke_decrypt(params, dk, c)

    assert len(actual) == 32
    assert actual == expected
