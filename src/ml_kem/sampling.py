from .encoding import bytes_to_bits
from .params import N, Q
from .polynomial import NttPolynomial, Polynomial
from .primitives import XOF


def sample_ntt(b: bytes) -> NttPolynomial:
    """FIPS 203 Algorithm 7 (SampleNTT).

    34バイトの入力から、一様分布に従う疑似ランダムな
    NTT表現を棄却サンプリングによって生成する。
    """
    ctx = XOF()
    ctx.absorb(b)

    a = [0] * N

    j = 0
    while j < N:
        c = ctx.squeeze(3)
        d1 = c[0] + 256 * (c[1] % 16)
        d2 = c[1] // 16 + 16 * c[2]

        if d1 < Q:
            a[j] = d1
            j += 1

        if d2 < Q and j < N:
            a[j] = d2
            j += 1

    return NttPolynomial(a)


def sample_poly_cbd(eta: int, b: bytes) -> Polynomial:
    """FIPS 203 Algorithm 8 (SamplePolyCBD).

    64 * eta バイトの入力から、中心化二項分布に従う
    疑似ランダムな多項式を生成する。
    """
    bits = bytes_to_bits(b)
    f = [0] * N
    for i in range(N):
        x = sum(bits[2 * i * eta + j] for j in range(eta))
        y = sum(bits[2 * i * eta + eta + j] for j in range(eta))
        f[i] = (x - y) % Q
    return Polynomial(f)
