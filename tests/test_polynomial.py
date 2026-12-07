import pytest

from ml_kem.params import N, Q
from ml_kem.polynomial import (
    Polynomial,
    poly_add,
    poly_mul,
    poly_scalar_mul,
    poly_sub,
)


def make_poly(*coefficients: int) -> Polynomial:
    """指定された係数を持つ多項式を生成する。"""
    return Polynomial(list(coefficients) + [0] * (N - len(coefficients)))


def test_poly_add() -> None:
    """多項式の加算と剰余演算を確認する。"""
    f = make_poly(1, 2, Q - 1)
    g = make_poly(3, 4, 2)

    assert poly_add(f, g) == make_poly(4, 6, 1)


def test_poly_sub() -> None:
    """多項式の減算と負数の剰余演算を確認する。"""
    f = make_poly(5, 2, 0)
    g = make_poly(3, 4, 1)

    assert poly_sub(f, g) == make_poly(2, Q - 2, Q - 1)


@pytest.mark.parametrize(
    ("scalar", "expected"),
    [
        (0, make_poly()),
        (1, make_poly(1, 2, Q - 1)),
        (2, make_poly(2, 4, Q - 2)),
        (-1, make_poly(Q - 1, Q - 2, 1)),
        (Q, make_poly()),
    ],
)
def test_poly_scalar_mul(
    scalar: int,
    expected: Polynomial,
) -> None:
    """スカラー乗算と剰余演算を確認する。"""
    f = make_poly(1, 2, Q - 1)

    assert poly_scalar_mul(scalar, f) == expected


def test_additive_identity() -> None:
    """加法単位元の性質を確認する。"""
    f = make_poly(1, 2, 3)
    zero = make_poly()

    assert poly_add(f, zero) == f
    assert poly_add(zero, f) == f


def test_additive_inverse() -> None:
    """加法逆元の性質を確認する。"""
    f = make_poly(1, 2, 3)

    assert poly_sub(f, f) == make_poly()
    assert poly_add(f, poly_scalar_mul(-1, f)) == make_poly()


def test_add_commutative() -> None:
    """加算の交換法則を確認する。"""
    f = make_poly(1, 2, 3)
    g = make_poly(4, 5, 6)

    assert poly_add(f, g) == poly_add(g, f)


def test_add_associative() -> None:
    """加算の結合法則を確認する。"""
    f = make_poly(1, 2, 3)
    g = make_poly(4, 5, 6)
    h = make_poly(7, 8, 9)

    assert poly_add(poly_add(f, g), h) == poly_add(f, poly_add(g, h))


def test_scalar_distributive() -> None:
    """スカラー乗算の分配法則を確認する。"""
    f = make_poly(1, 2, 3)
    g = make_poly(4, 5, 6)
    a = 17

    assert poly_scalar_mul(a, poly_add(f, g)) == poly_add(
        poly_scalar_mul(a, f),
        poly_scalar_mul(a, g),
    )


def test_input_immutability() -> None:
    """演算によって入力が変更されないことを確認する。"""
    f = make_poly(1, 2, 3)
    g = make_poly(4, 5, 6)

    original_f = f.copy()
    original_g = g.copy()

    poly_add(f, g)
    poly_sub(f, g)
    poly_scalar_mul(2, f)

    assert f == original_f
    assert g == original_g


def test_poly_mul() -> None:
    """通常の多項式乗算を確認する。"""
    f = make_poly(1, 2)
    g = make_poly(3, 4)

    assert poly_mul(f, g) == make_poly(3, 10, 8)


def test_poly_mul_modulo() -> None:
    """係数がQで剰余化されることを確認する。"""
    f = make_poly(Q - 1, 2)
    g = make_poly(2)

    assert poly_mul(f, g) == make_poly(Q - 2, 4)


def test_poly_mul_zero() -> None:
    """零元との乗算を確認する。"""
    f = make_poly(1, 2, 3)
    zero = make_poly()

    assert poly_mul(f, zero) == zero
    assert poly_mul(zero, f) == zero


def test_poly_mul_identity() -> None:
    """乗法単位元との乗算を確認する。"""
    f = make_poly(1, 2, 3)
    one = make_poly(1)

    assert poly_mul(f, one) == f
    assert poly_mul(one, f) == f


@pytest.mark.parametrize(
    ("i", "j", "degree", "coefficient"),
    [
        (0, 0, 0, 1),
        (127, 128, 255, 1),
        (255, 1, 0, Q - 1),
        (200, 100, 44, Q - 1),
        (255, 255, 254, Q - 1),
    ],
)
def test_poly_mul_negacyclic(
    i: int,
    j: int,
    degree: int,
    coefficient: int,
) -> None:
    """X^256 = -1による次数の折り返しを確認する。"""
    f = make_poly()
    g = make_poly()
    expected = make_poly()

    f[i] = 1
    g[j] = 1
    expected[degree] = coefficient

    assert poly_mul(f, g) == expected


def test_poly_mul_commutative() -> None:
    """乗算の交換法則を確認する。"""
    f = make_poly(1, 2, 3)
    g = make_poly(4, 5, 6)

    assert poly_mul(f, g) == poly_mul(g, f)


def test_poly_mul_associative() -> None:
    """乗算の結合法則を確認する。"""
    f = make_poly(1, 2, 3)
    g = make_poly(4, 5, 6)
    h = make_poly(7, 8, 9)

    assert poly_mul(poly_mul(f, g), h) == poly_mul(f, poly_mul(g, h))


def test_poly_mul_distributive() -> None:
    """乗算の分配法則を確認する。"""
    f = make_poly(1, 2, 3)
    g = make_poly(4, 5, 6)
    h = make_poly(7, 8, 9)

    assert poly_mul(f, poly_add(g, h)) == poly_add(
        poly_mul(f, g),
        poly_mul(f, h),
    )


def test_poly_mul_output_invariants() -> None:
    """出力の係数数と係数の範囲を確認する。"""
    f = Polynomial([Q - 1] * N)
    g = Polynomial([Q - 1] * N)

    h = poly_mul(f, g)

    assert len(h) == N
    assert all(0 <= x < Q for x in h)


def test_poly_mul_input_immutability() -> None:
    """乗算によって入力が変更されないことを確認する。"""
    f = make_poly(1, 2, 3)
    g = make_poly(4, 5, 6)

    original_f = f.copy()
    original_g = g.copy()

    poly_mul(f, g)

    assert f == original_f
    assert g == original_g
