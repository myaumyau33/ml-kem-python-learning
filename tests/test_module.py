from copy import deepcopy
from random import Random

import pytest

from ml_kem.module import (
    NttMatrix,
    NttVector,
    PolynomialVector,
    ntt_dot,
    ntt_matrix_transpose,
    ntt_matvec_mul,
    ntt_vector_add,
    vector_add,
    vector_inv_ntt,
    vector_ntt,
    vector_sub,
)
from ml_kem.ntt import inv_ntt, ntt, ntt_add
from ml_kem.params import N, Q
from ml_kem.polynomial import (
    NttPolynomial,
    Polynomial,
    poly_add,
    poly_mul,
)


def constant_poly(value: int) -> Polynomial:
    """定数多項式を生成する。"""
    return Polynomial([value % Q] + [0] * (N - 1))


def constant_vector(*values: int) -> PolynomialVector:
    """定数多項式からなるベクトルを生成する。"""
    return PolynomialVector([constant_poly(x) for x in values])


def random_vector(k: int, seed: int) -> PolynomialVector:
    """再現可能なランダム多項式ベクトルを生成する。"""
    rng = Random(seed)
    return PolynomialVector(
        [Polynomial([rng.randrange(Q) for _ in range(N)]) for _ in range(k)]
    )


def random_matrix(rows: int, cols: int, seed: int) -> NttMatrix:
    """再現可能なランダムNTT行列を生成する。"""
    rng = Random(seed)
    return NttMatrix(
        [
            [NttPolynomial([rng.randrange(Q) for _ in range(N)]) for _ in range(cols)]
            for _ in range(rows)
        ]
    )


def test_vector_add() -> None:
    f = constant_vector(1, 2, 3)
    g = constant_vector(4, 5, 6)

    assert vector_add(f, g) == constant_vector(5, 7, 9)


def test_vector_add_modulo() -> None:
    f = constant_vector(Q - 1, Q - 1)
    g = constant_vector(1, 2)

    assert vector_add(f, g) == constant_vector(0, 1)


def test_vector_sub() -> None:
    f = constant_vector(4, 5, 6)
    g = constant_vector(1, 2, 3)

    assert vector_sub(f, g) == constant_vector(3, 3, 3)


def test_vector_sub_modulo() -> None:
    f = constant_vector(0, 1)
    g = constant_vector(1, 3)

    assert vector_sub(f, g) == constant_vector(Q - 1, Q - 2)


def test_vector_add_dimension_mismatch() -> None:
    with pytest.raises(ValueError):
        vector_add(constant_vector(1, 2), constant_vector(3))


def test_vector_sub_dimension_mismatch() -> None:
    with pytest.raises(ValueError):
        vector_sub(constant_vector(1, 2), constant_vector(3))


@pytest.mark.parametrize("k", [2, 3, 4])
def test_vector_add_sub_roundtrip(k: int) -> None:
    f = random_vector(k, 0)
    g = random_vector(k, 1)

    assert vector_sub(vector_add(f, g), g) == f


def test_vector_add_sub_input_immutability() -> None:
    f = random_vector(3, 0)
    g = random_vector(3, 1)

    original_f = deepcopy(f)
    original_g = deepcopy(g)

    vector_add(f, g)
    vector_sub(f, g)

    assert f == original_f
    assert g == original_g


@pytest.mark.parametrize("k", [2, 3, 4])
def test_vector_ntt(k: int) -> None:
    f = random_vector(k, 0)

    expected = NttVector([ntt(x) for x in f])

    assert vector_ntt(f) == expected


@pytest.mark.parametrize("k", [2, 3, 4])
def test_vector_inv_ntt(k: int) -> None:
    f = vector_ntt(random_vector(k, 0))

    expected = PolynomialVector([inv_ntt(x) for x in f])

    assert vector_inv_ntt(f) == expected


@pytest.mark.parametrize("k", [2, 3, 4])
def test_vector_ntt_roundtrip(k: int) -> None:
    f = random_vector(k, 0)

    assert vector_inv_ntt(vector_ntt(f)) == f


@pytest.mark.parametrize("k", [2, 3, 4])
def test_vector_inv_ntt_roundtrip(k: int) -> None:
    f = NttVector(random_matrix(1, k, 0)[0])

    assert vector_ntt(vector_inv_ntt(f)) == f


def test_vector_ntt_input_immutability() -> None:
    f = random_vector(3, 0)
    original = deepcopy(f)

    vector_ntt(f)

    assert f == original


def test_vector_inv_ntt_input_immutability() -> None:
    f = vector_ntt(random_vector(3, 0))
    original = deepcopy(f)

    vector_inv_ntt(f)

    assert f == original


def test_ntt_add() -> None:
    f = NttPolynomial([1, 2] * (N // 2))
    g = NttPolynomial([3, 4] * (N // 2))

    assert ntt_add(f, g) == NttPolynomial([4, 6] * (N // 2))


def test_ntt_add_modulo() -> None:
    f = NttPolynomial([Q - 1] * N)
    g = NttPolynomial([2] * N)

    assert ntt_add(f, g) == NttPolynomial([1] * N)


@pytest.mark.parametrize("seed", range(5))
def test_ntt_add_linearity(seed: int) -> None:
    f = random_vector(1, seed)[0]
    g = random_vector(1, seed + 100)[0]

    assert ntt_add(ntt(f), ntt(g)) == ntt(poly_add(f, g))


def test_ntt_vector_add() -> None:
    f = vector_ntt(constant_vector(1, 2, 3))
    g = vector_ntt(constant_vector(4, 5, 6))

    assert ntt_vector_add(f, g) == vector_ntt(constant_vector(5, 7, 9))


@pytest.mark.parametrize("k", [2, 3, 4])
def test_ntt_vector_add_linearity(k: int) -> None:
    f = random_vector(k, 0)
    g = random_vector(k, 1)

    expected = vector_ntt(vector_add(f, g))
    actual = ntt_vector_add(vector_ntt(f), vector_ntt(g))

    assert actual == expected


def test_ntt_vector_add_dimension_mismatch() -> None:
    f = vector_ntt(constant_vector(1, 2))
    g = vector_ntt(constant_vector(3))

    with pytest.raises(ValueError):
        ntt_vector_add(f, g)


def test_ntt_vector_add_input_immutability() -> None:
    f = vector_ntt(random_vector(3, 0))
    g = vector_ntt(random_vector(3, 1))

    original_f = deepcopy(f)
    original_g = deepcopy(g)

    ntt_vector_add(f, g)

    assert f == original_f
    assert g == original_g


def test_ntt_dot() -> None:
    # 1 * 4 + 2 * 5 + 3 * 6 = 32
    f = vector_ntt(constant_vector(1, 2, 3))
    g = vector_ntt(constant_vector(4, 5, 6))

    assert ntt_dot(f, g) == ntt(constant_poly(32))


def test_ntt_dot_zero() -> None:
    f = vector_ntt(random_vector(3, 0))
    g = vector_ntt(constant_vector(0, 0, 0))

    assert ntt_dot(f, g) == NttPolynomial([0] * N)


def test_ntt_dot_empty() -> None:
    assert ntt_dot(NttVector([]), NttVector([])) == NttPolynomial([0] * N)


def test_ntt_dot_dimension_mismatch() -> None:
    f = vector_ntt(constant_vector(1, 2))
    g = vector_ntt(constant_vector(3))

    with pytest.raises(ValueError):
        ntt_dot(f, g)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_ntt_dot_reference(k: int) -> None:
    f = random_vector(k, 0)
    g = random_vector(k, 1)

    # 通常の多項式演算による内積
    expected = Polynomial([0] * N)
    for x, y in zip(f, g, strict=True):
        expected = poly_add(expected, poly_mul(x, y))

    # NTT領域で内積を計算し、逆変換する
    actual = inv_ntt(ntt_dot(vector_ntt(f), vector_ntt(g)))

    assert actual == expected


@pytest.mark.parametrize("k", [2, 3, 4])
def test_ntt_dot_commutative(k: int) -> None:
    f = vector_ntt(random_vector(k, 0))
    g = vector_ntt(random_vector(k, 1))

    assert ntt_dot(f, g) == ntt_dot(g, f)


def test_ntt_dot_input_immutability() -> None:
    f = vector_ntt(random_vector(3, 0))
    g = vector_ntt(random_vector(3, 1))

    original_f = deepcopy(f)
    original_g = deepcopy(g)

    ntt_dot(f, g)

    assert f == original_f
    assert g == original_g


def test_ntt_matvec_mul() -> None:
    # [1 2] [5]   [17]
    # [3 4] [6] = [39]
    a = NttMatrix(
        [
            [ntt(constant_poly(1)), ntt(constant_poly(2))],
            [ntt(constant_poly(3)), ntt(constant_poly(4))],
        ]
    )
    s = vector_ntt(constant_vector(5, 6))

    assert ntt_matvec_mul(a, s) == vector_ntt(constant_vector(17, 39))


def test_ntt_matvec_mul_rectangular() -> None:
    # [1 2 3] [7]   [50]
    # [4 5 6] [8] = [122]
    #         [9]
    a = NttMatrix(
        [
            [ntt(constant_poly(x)) for x in [1, 2, 3]],
            [ntt(constant_poly(x)) for x in [4, 5, 6]],
        ]
    )
    s = vector_ntt(constant_vector(7, 8, 9))

    assert ntt_matvec_mul(a, s) == vector_ntt(constant_vector(50, 122))


@pytest.mark.parametrize("k", [2, 3, 4])
def test_ntt_matvec_mul_identity(k: int) -> None:
    a = NttMatrix(
        [[ntt(constant_poly(int(i == j))) for j in range(k)] for i in range(k)]
    )
    s = vector_ntt(random_vector(k, 0))

    assert ntt_matvec_mul(a, s) == s


@pytest.mark.parametrize("k", [2, 3, 4])
def test_ntt_matvec_mul_zero(k: int) -> None:
    a = random_matrix(k, k, 0)
    s = vector_ntt(constant_vector(*([0] * k)))

    assert ntt_matvec_mul(a, s) == s


@pytest.mark.parametrize("k", [2, 3, 4])
def test_ntt_matvec_mul_reference(k: int) -> None:
    a = random_matrix(k, k, 0)
    s = random_vector(k, 1)

    # 通常の多項式表現を用いて行列ベクトル積を計算する
    expected = PolynomialVector([])

    for row in a:
        acc = Polynomial([0] * N)

        for x, y in zip(row, s, strict=True):
            acc = poly_add(acc, poly_mul(inv_ntt(x), y))

        expected.append(acc)

    # NTT領域で行列ベクトル積を計算し、逆変換する
    actual = vector_inv_ntt(ntt_matvec_mul(a, vector_ntt(s)))

    assert actual == expected


def test_ntt_matvec_mul_dimension_mismatch() -> None:
    a = random_matrix(2, 3, 0)
    s = vector_ntt(random_vector(2, 1))

    with pytest.raises(ValueError):
        ntt_matvec_mul(a, s)


def test_ntt_matvec_mul_input_immutability() -> None:
    a = random_matrix(3, 3, 0)
    s = vector_ntt(random_vector(3, 1))

    original_a = deepcopy(a)
    original_s = deepcopy(s)

    ntt_matvec_mul(a, s)

    assert a == original_a
    assert s == original_s


def test_ntt_matrix_transpose() -> None:
    a = NttMatrix(
        [
            [ntt(constant_poly(1)), ntt(constant_poly(2))],
            [ntt(constant_poly(3)), ntt(constant_poly(4))],
        ]
    )

    expected = NttMatrix(
        [
            [ntt(constant_poly(1)), ntt(constant_poly(3))],
            [ntt(constant_poly(2)), ntt(constant_poly(4))],
        ]
    )

    assert ntt_matrix_transpose(a) == expected


def test_ntt_matrix_transpose_rectangular() -> None:
    a = NttMatrix(
        [
            [ntt(constant_poly(x)) for x in [1, 2, 3]],
            [ntt(constant_poly(x)) for x in [4, 5, 6]],
        ]
    )

    expected = NttMatrix(
        [
            [ntt(constant_poly(x)) for x in [1, 4]],
            [ntt(constant_poly(x)) for x in [2, 5]],
            [ntt(constant_poly(x)) for x in [3, 6]],
        ]
    )

    assert ntt_matrix_transpose(a) == expected


@pytest.mark.parametrize(
    ("rows", "cols"),
    [(2, 2), (3, 3), (4, 4), (2, 3), (3, 2)],
)
def test_ntt_matrix_transpose_roundtrip(rows: int, cols: int) -> None:
    a = random_matrix(rows, cols, 0)

    assert ntt_matrix_transpose(ntt_matrix_transpose(a)) == a


@pytest.mark.parametrize(
    ("rows", "cols"),
    [(2, 2), (3, 3), (4, 4), (2, 3), (3, 2)],
)
def test_ntt_matrix_transpose_shape(rows: int, cols: int) -> None:
    a = random_matrix(rows, cols, 0)
    result = ntt_matrix_transpose(a)

    assert len(result) == cols
    assert all(len(row) == rows for row in result)


def test_ntt_matrix_transpose_invalid_shape() -> None:
    a = NttMatrix(
        [
            [ntt(constant_poly(1)), ntt(constant_poly(2))],
            [ntt(constant_poly(3))],
        ]
    )

    with pytest.raises(ValueError):
        ntt_matrix_transpose(a)


def test_ntt_matrix_transpose_input_immutability() -> None:
    a = random_matrix(3, 3, 0)
    original = deepcopy(a)

    ntt_matrix_transpose(a)

    assert a == original
