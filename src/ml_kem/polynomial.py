from typing import NewType

from .params import N, Q

# Element of R_q = Z_q[X] / (X^256 + 1)
Polynomial = NewType("Polynomial", list[int])

# Element of T_q (NTT representation of R_q)
NttPolynomial = NewType("NttPolynomial", list[int])


def poly_add(f: Polynomial, g: Polynomial) -> Polynomial:
    """R_q上の多項式の加算"""
    return Polynomial([(x + y) % Q for x, y in zip(f, g, strict=True)])


def poly_sub(f: Polynomial, g: Polynomial) -> Polynomial:
    """R_q上の多項式の減算"""
    return Polynomial([(x - y) % Q for x, y in zip(f, g, strict=True)])


def poly_scalar_mul(a: int, f: Polynomial) -> Polynomial:
    """R_q上の多項式のスカラー乗算"""
    return Polynomial([a * x % Q for x in f])


def poly_mul(f: Polynomial, g: Polynomial) -> Polynomial:
    """R_q上の素朴な多項式乗算（負巡回畳み込み）。

    計算量はO(N^2)。
    NTTによる多項式乗算の正しさを検証するために使用する。
    """
    h = [0] * N
    for i, x in enumerate(f):
        for j, y in enumerate(g):
            quotient, remainder = divmod(i + j, N)
            h[remainder] += (-1) ** quotient * x * y
    return Polynomial([x % Q for x in h])
