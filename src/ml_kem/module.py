from functools import reduce
from typing import NewType

from .ntt import inv_ntt, multiply_ntts, ntt, ntt_add
from .params import N
from .polynomial import NttPolynomial, Polynomial, poly_add, poly_sub

PolynomialVector = NewType("PolynomialVector", list[Polynomial])
PolynomialMatrix = NewType("PolynomialMatrix", list[list[Polynomial]])

NttVector = NewType("NttVector", list[NttPolynomial])
NttMatrix = NewType("NttMatrix", list[list[NttPolynomial]])


def vector_add(f: PolynomialVector, g: PolynomialVector) -> PolynomialVector:
    """R_q上の多項式ベクトルを成分ごとに加算する"""
    return PolynomialVector([poly_add(x, y) for x, y in zip(f, g, strict=True)])


def vector_sub(f: PolynomialVector, g: PolynomialVector) -> PolynomialVector:
    """R_q上の多項式ベクトルを成分ごとに減算する"""
    return PolynomialVector([poly_sub(x, y) for x, y in zip(f, g, strict=True)])


def vector_ntt(f: PolynomialVector) -> NttVector:
    """多項式ベクトルの各成分をNTT表現に変換する"""
    return NttVector([ntt(x) for x in f])


def vector_inv_ntt(f: NttVector) -> PolynomialVector:
    """NTTベクトルの各成分を通常の多項式表現に逆変換する"""
    return PolynomialVector([inv_ntt(x) for x in f])


def ntt_vector_add(f: NttVector, g: NttVector) -> NttVector:
    """T_q上の多項式ベクトルを成分ごとに加算する"""
    return NttVector([ntt_add(x, y) for x, y in zip(f, g, strict=True)])


def ntt_dot(f: NttVector, g: NttVector) -> NttPolynomial:
    """T_q上の多項式ベクトルの内積を計算する"""
    return reduce(
        ntt_add,
        (multiply_ntts(x, y) for x, y in zip(f, g, strict=True)),
        NttPolynomial([0] * N),
    )


def ntt_matvec_mul(a: NttMatrix, s: NttVector) -> NttVector:
    """T_q上の行列とベクトルの積を計算する"""
    return NttVector([ntt_dot(NttVector(row), s) for row in a])


def ntt_matrix_transpose(a: NttMatrix) -> NttMatrix:
    """T_q上の行列を転置する"""
    return NttMatrix([list(row) for row in zip(*a, strict=True)])
