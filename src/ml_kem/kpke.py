from ml_kem.ntt import inv_ntt
from ml_kem.polynomial import poly_add, poly_sub

from .encoding import byte_decode, byte_encode, compress, decompress
from .module import (
    NttMatrix,
    NttPolynomial,
    NttVector,
    Polynomial,
    PolynomialVector,
    ntt_dot,
    ntt_matrix_transpose,
    ntt_matvec_mul,
    ntt_vector_add,
    vector_add,
    vector_inv_ntt,
    vector_ntt,
)
from .params import ParameterSet
from .primitives import g, prf
from .sampling import sample_ntt, sample_poly_cbd


def kpke_keygen(
    params: ParameterSet,
    d: bytes,
) -> tuple[bytes, bytes]:
    """FIPS 203 Algorithm 13 (K-PKE.KeyGen).

    32バイトの乱数からK-PKEの公開鍵と秘密鍵を生成する。
    """
    k = params.k
    eta1 = params.eta1

    rho, sigma = g(d + bytes([k]))

    # 公開行列をNTT領域で直接生成する。
    a = generate_matrix(rho, k)

    # 秘密ベクトルを生成する。nonce: 0 ~ k-1
    s = PolynomialVector([sample_poly_cbd(eta1, prf(eta1, sigma, i)) for i in range(k)])

    # 誤差ベクトルを生成する。nonce: k ~ 2k-1
    e = PolynomialVector(
        [sample_poly_cbd(eta1, prf(eta1, sigma, k + i)) for i in range(k)]
    )

    ntt_s = vector_ntt(s)
    ntt_e = vector_ntt(e)

    # Module-LWE: t = As + e
    ntt_t = ntt_vector_add(
        ntt_matvec_mul(a, ntt_s),
        ntt_e,
    )

    # 公開鍵・秘密鍵をシリアライズする。
    ek_pke = b"".join(byte_encode(12, x) for x in ntt_t) + rho
    dk_pke = b"".join(byte_encode(12, x) for x in ntt_s)

    return ek_pke, dk_pke


def kpke_encrypt(
    params: ParameterSet,
    ek_pke: bytes,
    m: bytes,
    r: bytes,
) -> bytes:
    k = params.k
    eta1 = params.eta1
    eta2 = params.eta2
    du = params.du
    dv = params.dv

    ntt_t = NttVector(
        [
            NttPolynomial(byte_decode(12, ek_pke[384 * i : 384 * (i + 1)]))
            for i in range(k)
        ]
    )
    rho = ek_pke[384 * k : 384 * k + 32]
    a = generate_matrix(rho, k)

    y = PolynomialVector([sample_poly_cbd(eta1, prf(eta1, r, i)) for i in range(k)])
    e1 = PolynomialVector(
        [sample_poly_cbd(eta2, prf(eta2, r, k + i)) for i in range(k)]
    )
    e2 = sample_poly_cbd(eta2, prf(eta2, r, 2 * k))
    ntt_y = vector_ntt(y)
    u = vector_add(vector_inv_ntt(ntt_matvec_mul(ntt_matrix_transpose(a), ntt_y)), e1)
    mu = Polynomial([decompress(1, x) for x in byte_decode(1, m)])
    v = poly_add(poly_add(inv_ntt(ntt_dot(ntt_t, ntt_y)), e2), mu)

    c1 = b"".join(byte_encode(du, [compress(du, uij) for uij in ui]) for ui in u)
    c2 = byte_encode(dv, [compress(dv, vi) for vi in v])

    return c1 + c2


def kpke_decrypt(
    params: ParameterSet,
    dk_pke: bytes,
    c: bytes,
) -> bytes:
    k = params.k
    du = params.du
    dv = params.dv

    c1 = c[0 : 32 * du * k]
    c2 = c[32 * du * k : 32 * (du * k + dv)]
    u = PolynomialVector(
        [
            Polynomial(
                [
                    decompress(du, x)
                    for x in byte_decode(du, c1[32 * du * i : 32 * du * (i + 1)])
                ]
            )
            for i in range(k)
        ]
    )
    v = Polynomial([decompress(dv, x) for x in byte_decode(dv, c2)])
    ntt_s = NttVector(
        [
            NttPolynomial(byte_decode(12, dk_pke[384 * i : 384 * (i + 1)]))
            for i in range(k)
        ]
    )
    w = poly_sub(v, inv_ntt(ntt_dot(ntt_s, vector_ntt(u))))
    m = byte_encode(1, [compress(1, wi) for wi in w])

    return m


def generate_matrix(rho: bytes, k: int) -> NttMatrix:
    return NttMatrix(
        [[sample_ntt(rho + bytes([j, i])) for j in range(k)] for i in range(k)]
    )
