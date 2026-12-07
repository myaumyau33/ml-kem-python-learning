from random import Random

import pytest

from ml_kem.ntt import (
    base_case_multiply,
    bit_reverse7,
    inv_ntt,
    multiply_ntts,
    ntt,
)
from ml_kem.params import ZETA, N, Q
from ml_kem.polynomial import NttPolynomial, Polynomial, poly_mul


@pytest.mark.parametrize(
    ("r", "expected"),
    [
        (0, 0),
        (1, 64),
        (2, 32),
        (13, 88),
        (64, 1),
        (127, 127),
    ],
)
def test_bit_reverse7(r: int, expected: int) -> None:
    """7ビットの反転結果を確認する。"""
    assert bit_reverse7(r) == expected


def test_bit_reverse7_exhaustive() -> None:
    """全入力についてビット反転の正しさを確認する。"""
    for r in range(128):
        expected = int(f"{r:07b}"[::-1], 2)
        assert bit_reverse7(r) == expected


def test_bit_reverse7_involution() -> None:
    """2回反転すると元の値に戻ることを確認する。"""
    for r in range(128):
        assert bit_reverse7(bit_reverse7(r)) == r


def reference_ntt(f: Polynomial) -> NttPolynomial:
    """FIPS 203 式(4.13)に基づくNTTの参照実装。

    128個の二次式 X^2 - gamma による剰余を直接計算する。
    バタフライ演算を使用しないため、計算量はO(N^2)。
    """
    ret: list[int] = []

    for i in range(N // 2):
        # テスト対象のbit_reverse7には依存しない
        rev = int(f"{i:07b}"[::-1], 2)
        gamma = pow(ZETA, 2 * rev + 1, Q)

        # X^2 = gammaとして偶数次・奇数次の項を集約する
        a = sum(f[2 * j] * pow(gamma, j, Q) for j in range(N // 2)) % Q

        b = sum(f[2 * j + 1] * pow(gamma, j, Q) for j in range(N // 2)) % Q

        ret.extend((a, b))

    return NttPolynomial(ret)


def random_coefficients(seed: int) -> list[int]:
    """再現可能なランダム係数を生成する。"""
    rng = Random(seed)
    return [rng.randrange(Q) for _ in range(N)]


def test_ntt_zero() -> None:
    """零多項式のNTTを確認する。"""
    f = Polynomial([0] * N)

    assert ntt(f) == NttPolynomial([0] * N)


def test_ntt_one() -> None:
    """定数多項式1のNTTを確認する。"""
    f = Polynomial([1] + [0] * (N - 1))

    assert ntt(f) == NttPolynomial([1, 0] * (N // 2))


def test_ntt_x() -> None:
    """多項式XのNTTを確認する。"""
    f = Polynomial([0, 1] + [0] * (N - 2))

    assert ntt(f) == NttPolynomial([0, 1] * (N // 2))


@pytest.mark.parametrize("seed", range(5))
def test_ntt_reference(seed: int) -> None:
    """数学的な定義に基づく参照実装と比較する。"""
    f = Polynomial(random_coefficients(seed))

    assert ntt(f) == reference_ntt(f)


def test_ntt_output_invariants() -> None:
    """出力の係数数と係数の範囲を確認する。"""
    f = Polynomial(random_coefficients(0))
    result = ntt(f)

    assert len(result) == N
    assert all(0 <= x < Q for x in result)


def test_ntt_input_immutability() -> None:
    """NTTによって入力が変更されないことを確認する。"""
    f = Polynomial(random_coefficients(0))
    original = f.copy()

    ntt(f)

    assert f == original


def test_inv_ntt_zero() -> None:
    """零元の逆NTTを確認する。"""
    f = NttPolynomial([0] * N)

    assert inv_ntt(f) == Polynomial([0] * N)


def test_inv_ntt_one() -> None:
    """乗法単位元の逆NTTを確認する。"""
    f = NttPolynomial([1, 0] * (N // 2))

    assert inv_ntt(f) == Polynomial([1] + [0] * (N - 1))


@pytest.mark.parametrize("seed", range(5))
def test_inv_ntt_reference(seed: int) -> None:
    """参照NTTの結果から元の多項式を復元できることを確認する。"""
    f = Polynomial(random_coefficients(seed))

    assert inv_ntt(reference_ntt(f)) == f


def test_inv_ntt_output_invariants() -> None:
    """出力の係数数と係数の範囲を確認する。"""
    f = NttPolynomial(random_coefficients(0))
    result = inv_ntt(f)

    assert len(result) == N
    assert all(0 <= x < Q for x in result)


def test_inv_ntt_input_immutability() -> None:
    """逆NTTによって入力が変更されないことを確認する。"""
    f = NttPolynomial(random_coefficients(0))
    original = f.copy()

    inv_ntt(f)

    assert f == original


@pytest.mark.parametrize("seed", range(10))
def test_ntt_roundtrip(seed: int) -> None:
    """NTT^-1(NTT(f)) = fを確認する。"""
    f = Polynomial(random_coefficients(seed))

    assert inv_ntt(ntt(f)) == f


@pytest.mark.parametrize("seed", range(10))
def test_inv_ntt_roundtrip(seed: int) -> None:
    """NTT(NTT^-1(f)) = fを確認する。"""
    f = NttPolynomial(random_coefficients(seed))

    assert ntt(inv_ntt(f)) == f


@pytest.mark.parametrize("coefficient", [0, 1, Q - 1])
def test_ntt_roundtrip_boundary(coefficient: int) -> None:
    """境界値で構成された多項式の往復変換を確認する。"""
    f = Polynomial([coefficient] * N)

    assert inv_ntt(ntt(f)) == f


@pytest.mark.parametrize(
    ("a0", "a1", "b0", "b1", "gamma", "expected"),
    [
        # 零元との乗算
        (0, 0, 3, 4, 17, (0, 0)),
        # 単位元との乗算
        (1, 0, 3, 4, 17, (3, 4)),
        # 定数同士の乗算
        (2, 0, 3, 0, 17, (6, 0)),
        # X * X = gamma
        (0, 1, 0, 1, 17, (17, 0)),
        # X * X = gamma（異なるgamma）
        (0, 1, 0, 1, 42, (42, 0)),
        # (1 + 2X)(3 + 4X) = 139 + 10X
        (1, 2, 3, 4, 17, (139, 10)),
        # 定数項の剰余演算
        (Q - 1, 0, Q - 1, 0, 17, (1, 0)),
        # 一次項の剰余演算
        (Q - 1, 0, 0, Q - 1, 17, (0, 1)),
        # 両方の係数の剰余演算
        (Q - 1, Q - 1, Q - 1, Q - 1, 17, (18, 2)),
    ],
)
def test_base_case_multiply(
    a0: int,
    a1: int,
    b0: int,
    b1: int,
    gamma: int,
    expected: tuple[int, int],
) -> None:
    assert base_case_multiply(a0, a1, b0, b1, gamma) == expected


def test_multiply_ntts_zero() -> None:
    """零元との乗算を確認する。"""
    f = NttPolynomial(random_coefficients(0))
    zero = NttPolynomial([0] * N)

    assert multiply_ntts(f, zero) == zero


def test_multiply_ntts_one() -> None:
    """乗法単位元との乗算を確認する。"""
    f = NttPolynomial(random_coefficients(0))
    one = NttPolynomial([1, 0] * (N // 2))

    assert multiply_ntts(f, one) == f


def test_multiply_ntts_x_squared() -> None:
    """各組に対応するgammaが正しく使用されることを確認する。"""
    x = NttPolynomial([0, 1] * (N // 2))

    expected: list[int] = []

    for i in range(N // 2):
        # テスト対象のbit_reverse7には依存しない
        rev = int(f"{i:07b}"[::-1], 2)
        gamma = pow(ZETA, 2 * rev + 1, Q)
        expected.extend((gamma, 0))

    assert multiply_ntts(x, x) == NttPolynomial(expected)


@pytest.mark.parametrize("seed", range(5))
def test_multiply_ntts_commutative(seed: int) -> None:
    """乗算の交換法則を確認する。"""
    f = NttPolynomial(random_coefficients(seed))
    g = NttPolynomial(random_coefficients(seed + 100))

    assert multiply_ntts(f, g) == multiply_ntts(g, f)


@pytest.mark.parametrize("seed", range(5))
def test_multiply_ntts_associative(seed: int) -> None:
    """乗算の結合法則を確認する。"""
    f = NttPolynomial(random_coefficients(seed))
    g = NttPolynomial(random_coefficients(seed + 100))
    h = NttPolynomial(random_coefficients(seed + 200))

    assert multiply_ntts(multiply_ntts(f, g), h) == multiply_ntts(
        f, multiply_ntts(g, h)
    )


def test_multiply_ntts_output_invariants() -> None:
    """出力の係数数と係数の範囲を確認する。"""
    f = NttPolynomial(random_coefficients(0))
    g = NttPolynomial(random_coefficients(1))

    result = multiply_ntts(f, g)

    assert len(result) == N
    assert all(0 <= x < Q for x in result)


def test_multiply_ntts_input_immutability() -> None:
    """乗算によって入力が変更されないことを確認する。"""
    f = NttPolynomial(random_coefficients(0))
    g = NttPolynomial(random_coefficients(1))

    original_f = f.copy()
    original_g = g.copy()

    multiply_ntts(f, g)

    assert f == original_f
    assert g == original_g


@pytest.mark.parametrize("seed", range(10))
def test_ntt_polynomial_multiplication(seed: int) -> None:
    """通常の多項式乗算とNTTを利用した乗算を比較する。"""
    f = Polynomial(random_coefficients(seed))
    g = Polynomial(random_coefficients(seed + 100))

    expected = poly_mul(f, g)
    actual = inv_ntt(multiply_ntts(ntt(f), ntt(g)))

    assert actual == expected


@pytest.mark.parametrize(
    ("a", "b", "degree", "coefficient"),
    [
        (0, 0, 0, 1),
        (1, 1, 2, 1),
        (128, 127, 255, 1),
        (128, 128, 0, Q - 1),
        (255, 1, 0, Q - 1),
        (255, 2, 1, Q - 1),
        (255, 255, 254, Q - 1),
    ],
)
def test_ntt_monomial_multiplication(
    a: int,
    b: int,
    degree: int,
    coefficient: int,
) -> None:
    """単項式の乗算とX^256 = -1による次数の折り返しを確認する。"""
    f = Polynomial([0] * N)
    g = Polynomial([0] * N)
    expected = Polynomial([0] * N)

    f[a] = 1
    g[b] = 1
    expected[degree] = coefficient

    actual = inv_ntt(multiply_ntts(ntt(f), ntt(g)))

    assert actual == expected
