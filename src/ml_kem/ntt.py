from .params import ZETA, Q
from .polynomial import NttPolynomial, Polynomial, poly_scalar_mul


def bit_reverse7(r: int) -> int:
    """7ビット整数のビット順序を反転する"""
    ret = 0
    for i in range(7):
        ret |= ((r >> i) & 1) << (6 - i)
    return ret


def ntt(f: Polynomial) -> NttPolynomial:
    """R_q上の多項式をNTT表現T_qに変換する"""
    ret = NttPolynomial(f.copy())
    i = 1
    length = 128
    while length >= 2:
        for start in range(0, 256, 2 * length):
            zeta = pow(ZETA, bit_reverse7(i), Q)
            i += 1
            for j in range(start, start + length):
                t = zeta * ret[j + length] % Q
                ret[j + length] = (ret[j] - t) % Q
                ret[j] = (ret[j] + t) % Q
        length //= 2
    return ret


def inv_ntt(f: NttPolynomial) -> Polynomial:
    """NTT表現T_qをR_q上の多項式に逆変換する"""
    ret = Polynomial(f.copy())
    i = 127
    length = 2
    while length <= 128:
        for start in range(0, 256, 2 * length):
            zeta = pow(ZETA, bit_reverse7(i), Q)
            i -= 1
            for j in range(start, start + length):
                t = ret[j] % Q
                ret[j] = (t + ret[j + length]) % Q
                ret[j + length] = zeta * (ret[j + length] - t) % Q
        length *= 2
    ret = poly_scalar_mul(3303, ret)
    return ret


def base_case_multiply(
    a0: int, a1: int, b0: int, b1: int, gamma: int
) -> tuple[int, int]:
    """FIPS 203 Algorithm 12 (BaseCaseMultiply)"""
    c0 = (a0 * b0 + a1 * b1 * gamma) % Q
    c1 = (a0 * b1 + a1 * b0) % Q
    return (c0, c1)


def multiply_ntts(f: NttPolynomial, g: NttPolynomial) -> NttPolynomial:
    """FIPS 203 Algorithm 11 (MultiplyNTTs)"""
    h = NttPolynomial([0] * 256)
    for i in range(128):
        h[2 * i], h[2 * i + 1] = base_case_multiply(
            f[2 * i],
            f[2 * i + 1],
            g[2 * i],
            g[2 * i + 1],
            pow(ZETA, 2 * bit_reverse7(i) + 1, Q),
        )
    return h


def ntt_add(f: NttPolynomial, g: NttPolynomial) -> NttPolynomial:
    """T_q上の多項式を係数ごとに加算する"""
    return NttPolynomial([(x + y) % Q for x, y in zip(f, g, strict=True)])
