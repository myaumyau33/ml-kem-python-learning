from collections import Counter
from hashlib import shake_128
from math import comb
from random import Random
from unittest.mock import patch

import pytest

from ml_kem.params import N, Q
from ml_kem.primitives import prf
from ml_kem.sampling import sample_ntt, sample_poly_cbd


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_sample_ntt_length_and_range(seed: int) -> None:
    rng = Random(seed)
    b = rng.randbytes(34)

    result = sample_ntt(b)

    assert len(result) == N
    assert all(0 <= x < Q for x in result)


def test_sample_ntt_deterministic() -> None:
    b = bytes(range(34))

    assert sample_ntt(b) == sample_ntt(b)


def test_sample_ntt_different_seeds() -> None:
    b1 = bytes(34)
    b2 = bytes([1]) * 34

    assert sample_ntt(b1) != sample_ntt(b2)


def test_sample_ntt_different_indices() -> None:
    rho = bytes(range(32))

    a00 = sample_ntt(rho + bytes([0, 0]))
    a01 = sample_ntt(rho + bytes([1, 0]))
    a10 = sample_ntt(rho + bytes([0, 1]))
    a11 = sample_ntt(rho + bytes([1, 1]))

    assert (
        len(
            {
                tuple(a00),
                tuple(a01),
                tuple(a10),
                tuple(a11),
            }
        )
        == 4
    )


def reference_sample_ntt(b: bytes) -> list[int]:
    """24ビット整数を12ビットずつに分割する参照実装。"""
    stream = shake_128(b).digest(4096)
    result: list[int] = []

    for offset in range(0, len(stream) - 2, 3):
        v = int.from_bytes(stream[offset : offset + 3], "little")

        candidates = (v & 0xFFF, v >> 12)

        for candidate in candidates:
            if candidate < Q:
                result.append(candidate)

                if len(result) == N:
                    return result

    raise RuntimeError("Insufficient reference stream")


@pytest.mark.parametrize("seed", range(10))
def test_sample_ntt_reference(seed: int) -> None:
    rng = Random(seed)
    b = rng.randbytes(34)

    assert sample_ntt(b) == reference_sample_ntt(b)


def pack_candidates(d1: int, d2: int) -> bytes:
    """2個の12ビット整数を3バイトに格納する。"""
    return (d1 | (d2 << 12)).to_bytes(3, "little")


@pytest.mark.parametrize(
    ("d1", "d2", "expected"),
    [
        (0, 0, [0, 0]),
        (Q - 1, Q - 1, [Q - 1, Q - 1]),
        (Q, 100, [100]),
        (100, Q, [100]),
        (4095, 100, [100]),
        (100, 4095, [100]),
        (Q, Q, []),
        (4095, 4095, []),
        (123, 456, [123, 456]),
    ],
)
def test_sample_ntt_rejection(
    d1: int,
    d2: int,
    expected: list[int],
) -> None:
    chunks = [
        pack_candidates(d1, d2),
        *([pack_candidates(42, 42)] * 128),
    ]

    with patch("ml_kem.sampling.XOF") as mock_xof:
        ctx = mock_xof.return_value
        ctx.squeeze.side_effect = chunks

        result = sample_ntt(bytes(34))

        assert result == expected + [42] * (N - len(expected))

        ctx.absorb.assert_called_once_with(bytes(34))

        assert all(call.args == (3,) for call in ctx.squeeze.call_args_list)


def test_sample_ntt_stops_at_n() -> None:
    chunks = [
        *([pack_candidates(1, 1)] * 127),
        pack_candidates(2, Q),
        pack_candidates(3, 4),
    ]

    with patch("ml_kem.sampling.XOF") as mock_xof:
        ctx = mock_xof.return_value
        ctx.squeeze.side_effect = chunks

        result = sample_ntt(bytes(34))

        assert len(result) == N
        assert result == [1] * 254 + [2, 3]
        assert ctx.squeeze.call_count == 129


@pytest.mark.parametrize("eta", [2, 3])
@pytest.mark.parametrize("seed", range(5))
def test_sample_poly_cbd_length_and_range(
    eta: int,
    seed: int,
) -> None:
    rng = Random(seed)
    b = rng.randbytes(64 * eta)

    result = sample_poly_cbd(eta, b)

    assert len(result) == N
    assert all(0 <= x < Q for x in result)

    assert all(0 <= x <= eta or Q - eta <= x < Q for x in result)


@pytest.mark.parametrize("eta", [2, 3])
def test_sample_poly_cbd_deterministic(eta: int) -> None:
    b = Random(0).randbytes(64 * eta)

    assert sample_poly_cbd(eta, b) == sample_poly_cbd(eta, b)


@pytest.mark.parametrize("eta", [2, 3])
def test_sample_poly_cbd_zero(eta: int) -> None:
    b = bytes(64 * eta)

    assert sample_poly_cbd(eta, b) == [0] * N


@pytest.mark.parametrize("eta", [2, 3])
def test_sample_poly_cbd_all_ones(eta: int) -> None:
    b = b"\xff" * (64 * eta)

    assert sample_poly_cbd(eta, b) == [0] * N


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (0x00, 0),
        (0x11, 1),
        (0x33, 2),
        (0x44, Q - 1),
        (0xCC, Q - 2),
        (0x55, 0),
        (0xFF, 0),
    ],
)
def test_sample_poly_cbd_eta2(
    data: int,
    expected: int,
) -> None:
    b = bytes([data]) * 128

    assert sample_poly_cbd(2, b) == [expected] * N


def test_sample_poly_cbd_eta2_bit_order() -> None:
    b = b"\xc3" * 128

    assert sample_poly_cbd(2, b) == [2, Q - 2] * 128


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"\x00\x00\x00", 0),
        (b"\xc7\x71\x1c", 3),
        (b"\x38\x8e\xe3", Q - 3),
        (b"\xff\xff\xff", 0),
    ],
)
def test_sample_poly_cbd_eta3(
    data: bytes,
    expected: int,
) -> None:
    b = data * 64

    assert sample_poly_cbd(3, b) == [expected] * N


def test_sample_poly_cbd_eta3_bit_order() -> None:
    # 6ビットずつ、下位ビットから以下の値を格納する。
    # 000111 ->  3
    # 111000 -> -3
    # 000001 ->  1
    # 001000 -> -1

    v = 0b000111
    v |= 0b111000 << 6
    v |= 0b000001 << 12
    v |= 0b001000 << 18

    b = v.to_bytes(3, "little") * 64

    assert sample_poly_cbd(3, b) == [3, Q - 3, 1, Q - 1] * 64


def reference_sample_poly_cbd(
    eta: int,
    b: bytes,
) -> list[int]:
    v = int.from_bytes(b, "little")
    mask = (1 << eta) - 1

    result: list[int] = []

    for i in range(N):
        chunk = v >> (2 * eta * i)

        x = (chunk & mask).bit_count()
        y = ((chunk >> eta) & mask).bit_count()

        result.append((x - y) % Q)

    return result


@pytest.mark.parametrize("eta", [2, 3])
@pytest.mark.parametrize("seed", range(10))
def test_sample_poly_cbd_reference(
    eta: int,
    seed: int,
) -> None:
    b = Random(seed).randbytes(64 * eta)

    assert sample_poly_cbd(eta, b) == reference_sample_poly_cbd(eta, b)


@pytest.mark.parametrize("eta", [2, 3])
def test_sample_poly_cbd_exact_distribution(eta: int) -> None:
    counts: Counter[int] = Counter()

    for pattern in range(1 << (2 * eta)):
        b = pattern.to_bytes(64 * eta, "little")

        result = sample_poly_cbd(eta, b)
        value = result[0]

        # Z_qの標準代表元を符号付き整数に戻す。
        if value > Q // 2:
            value -= Q

        counts[value] += 1

    expected = {z: comb(2 * eta, z + eta) for z in range(-eta, eta + 1)}

    assert counts == expected


@pytest.mark.parametrize("eta", [2, 3])
@pytest.mark.parametrize("nonce", [0, 1, 127, 255])
def test_sample_poly_cbd_with_prf(
    eta: int,
    nonce: int,
) -> None:
    seed = bytes(range(32))
    b = prf(eta, seed, nonce)

    result = sample_poly_cbd(eta, b)

    assert len(result) == N
    assert result == reference_sample_poly_cbd(eta, b)


@pytest.mark.parametrize("eta", [2, 3])
def test_sample_poly_cbd_different_nonces(eta: int) -> None:
    seed = bytes(range(32))

    f = sample_poly_cbd(eta, prf(eta, seed, 0))
    g = sample_poly_cbd(eta, prf(eta, seed, 1))

    assert f != g
