import pytest

from ml_kem.params import (
    ML_KEM_512,
    ML_KEM_768,
    ML_KEM_1024,
    SHARED_SECRET_SIZE,
    ZETA,
    N,
    ParameterSet,
    Q,
)


def test_constants() -> None:
    """固定定数が仕様と一致することを確認する。"""
    assert N == 256
    assert Q == 3329
    assert ZETA == 17
    assert SHARED_SECRET_SIZE == 32


def test_primitive_root() -> None:
    """ZETAが原始256乗根であることを確認する。"""
    assert pow(ZETA, N, Q) == 1
    assert pow(ZETA, N // 2, Q) == Q - 1


@pytest.mark.parametrize(
    ("params", "k", "eta1", "eta2", "du", "dv"),
    [
        (ML_KEM_512, 2, 3, 2, 10, 4),
        (ML_KEM_768, 3, 2, 2, 10, 4),
        (ML_KEM_1024, 4, 2, 2, 11, 5),
    ],
)
def test_parameter_set(
    params: ParameterSet,
    k: int,
    eta1: int,
    eta2: int,
    du: int,
    dv: int,
) -> None:
    """FIPS 203 Table 2との一致を確認する。"""
    assert params.k == k
    assert params.eta1 == eta1
    assert params.eta2 == eta2
    assert params.du == du
    assert params.dv == dv


@pytest.mark.parametrize(
    ("params", "ek_size", "dk_size", "c_size"),
    [
        (ML_KEM_512, 800, 1632, 768),
        (ML_KEM_768, 1184, 2400, 1088),
        (ML_KEM_1024, 1568, 3168, 1568),
    ],
)
def test_sizes(
    params: ParameterSet,
    ek_size: int,
    dk_size: int,
    c_size: int,
) -> None:
    """FIPS 203 Table 3との一致を確認する（単位: bytes）。"""
    assert params.encapsulation_key_size == ek_size
    assert params.decapsulation_key_size == dk_size
    assert params.ciphertext_size == c_size
