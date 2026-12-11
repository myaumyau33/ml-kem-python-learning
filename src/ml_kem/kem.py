from secrets import token_bytes

from ml_kem.encoding import byte_decode, byte_encode

from .kpke import kpke_decrypt, kpke_encrypt, kpke_keygen
from .params import ParameterSet, validate_parameter_set
from .primitives import g, h, j


def ml_kem_keygen_internal(
    params: ParameterSet,
    d: bytes,
    z: bytes,
) -> tuple[bytes, bytes]:
    """FIPS 203 Algorithm 16 (ML-KEM.KeyGen_internal)."""
    ek_pke, dk_pke = kpke_keygen(params, d)

    return ek_pke, dk_pke + ek_pke + h(ek_pke) + z


def ml_kem_encaps_internal(
    params: ParameterSet,
    ek: bytes,
    m: bytes,
) -> tuple[bytes, bytes]:
    """FIPS 203 Algorithm 17 (ML-KEM.Encaps_internal)."""
    shared_secret, r = g(m + h(ek))
    c = kpke_encrypt(params, ek, m, r)
    return shared_secret, c


def ml_kem_decaps_internal(
    params: ParameterSet,
    dk: bytes,
    c: bytes,
) -> bytes:
    """FIPS 203 Algorithm 18 (ML-KEM.Decaps_internal)."""
    k = params.k

    dk_pke = dk[0 : 384 * k]
    ek_pke = dk[384 * k : 768 * k + 32]
    h_ek = dk[768 * k + 32 : 768 * k + 64]
    z = dk[768 * k + 64 : 768 * k + 96]

    m = kpke_decrypt(params, dk_pke, c)
    shared_secret, r = g(m + h_ek)

    # Compute the fallback key unconditionally.
    fallback_secret = j(z + c)

    # Re-encrypt the recovered message.
    c_prime = kpke_encrypt(params, ek_pke, m, r)

    # Implicit rejection.
    if c_prime != c:
        shared_secret = fallback_secret

    return shared_secret


def ml_kem_keygen(
    params: ParameterSet,
) -> tuple[bytes, bytes]:
    validate_parameter_set(params)
    d = token_bytes(32)
    z = token_bytes(32)

    return ml_kem_keygen_internal(params, d, z)


def validate_encapsulation_key(
    params: ParameterSet,
    ek: bytes,
) -> None:
    if type(ek) is not bytes or len(ek) != params.encapsulation_key_size:
        raise ValueError("Invalid encapsulation key type or size")

    for i in range(params.k):
        b = ek[384 * i : 384 * (i + 1)]
        test = byte_encode(12, byte_decode(12, b))

        if test != b:
            raise ValueError("Non-canonical encapsulation key")


def ml_kem_encaps(
    params: ParameterSet,
    ek: bytes,
) -> tuple[bytes, bytes]:
    validate_parameter_set(params)
    validate_encapsulation_key(params, ek)
    m = token_bytes(32)
    return ml_kem_encaps_internal(params, ek, m)


def validate_decapsulation_input(
    params: ParameterSet,
    dk: bytes,
    c: bytes,
) -> None:
    if type(c) is not bytes or len(c) != params.ciphertext_size:
        raise ValueError("Invalid ciphertext type or size")
    if type(dk) is not bytes or len(dk) != params.decapsulation_key_size:
        raise ValueError("Invalid decapsulation key type or size")
    test = h(dk[384 * params.k : 768 * params.k + 32])
    if test != dk[768 * params.k + 32 : 768 * params.k + 64]:
        raise ValueError("Decapsulation key hash mismatch")


def ml_kem_decaps(
    params: ParameterSet,
    dk: bytes,
    c: bytes,
) -> bytes:
    validate_parameter_set(params)
    validate_decapsulation_input(params, dk, c)
    return ml_kem_decaps_internal(params, dk, c)
