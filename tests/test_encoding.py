from fractions import Fraction
from random import Random

import pytest

from ml_kem.encoding import (
    bits_to_bytes,
    byte_decode,
    byte_encode,
    bytes_to_bits,
    compress,
    decompress,
)
from ml_kem.params import N, Q


@pytest.mark.parametrize(
    ("bits", "expected"),
    [
        ([], b""),
        ([0] * 8, b"\x00"),
        ([1] * 8, b"\xff"),
        ([1, 0, 0, 0, 0, 0, 0, 0], b"\x01"),
        ([0, 0, 0, 0, 0, 0, 0, 1], b"\x80"),
        ([1, 1, 0, 1, 0, 0, 0, 0], b"\x0b"),
        ([1, 0, 1, 0, 1, 0, 1, 0], b"\x55"),
        ([1] * 8 + [0] * 8, b"\xff\x00"),
    ],
)
def test_bits_to_bytes(bits: list[int], expected: bytes) -> None:
    assert bits_to_bytes(bits) == expected


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"", []),
        (b"\x00", [0] * 8),
        (b"\xff", [1] * 8),
        (b"\x01", [1, 0, 0, 0, 0, 0, 0, 0]),
        (b"\x80", [0, 0, 0, 0, 0, 0, 0, 1]),
        (b"\x0b", [1, 1, 0, 1, 0, 0, 0, 0]),
        (b"\x55", [1, 0, 1, 0, 1, 0, 1, 0]),
        (b"\xff\x00", [1] * 8 + [0] * 8),
    ],
)
def test_bytes_to_bits(data: bytes, expected: list[int]) -> None:
    assert bytes_to_bits(data) == expected


def test_bits_bytes_roundtrip() -> None:
    """取り得るすべてのバイト値を検証する。"""
    data = bytes(range(256))

    bits = bytes_to_bits(data)

    assert len(bits) == 8 * len(data)
    assert all(bit in (0, 1) for bit in bits)
    assert bits_to_bytes(bits) == data


def test_bytes_bits_roundtrip() -> None:
    rng = Random(0)
    bits = [rng.randrange(2) for _ in range(2048)]

    assert bytes_to_bits(bits_to_bytes(bits)) == bits


def test_byte_encode_d1() -> None:
    f = [1, 0, 1, 0, 1, 0, 1, 0] * 32

    assert byte_encode(1, f) == b"\x55" * 32


def test_byte_encode_d4() -> None:
    f = [3, 5] * 128

    assert byte_encode(4, f) == b"\x53" * 128


def test_byte_encode_d8() -> None:
    f = list(range(256))

    assert byte_encode(8, f) == bytes(range(256))


def test_byte_encode_d12() -> None:
    f = [0x123, 0x456] * 128

    assert byte_encode(12, f) == b"\x23\x61\x45" * 128


@pytest.mark.parametrize("d", range(1, 13))
def test_byte_encode_zero(d: int) -> None:
    assert byte_encode(d, [0] * N) == bytes(32 * d)


@pytest.mark.parametrize("d", range(1, 13))
def test_byte_encode_length(d: int) -> None:
    m = Q if d == 12 else 1 << d
    f = [i % m for i in range(N)]

    result = byte_encode(d, f)

    assert isinstance(result, bytes)
    assert len(result) == 32 * d


def test_byte_decode_d1() -> None:
    assert byte_decode(1, b"\x55" * 32) == [1, 0, 1, 0, 1, 0, 1, 0] * 32


def test_byte_decode_d4() -> None:
    assert byte_decode(4, b"\x53" * 128) == [3, 5] * 128


def test_byte_decode_d8() -> None:
    assert byte_decode(8, bytes(range(256))) == list(range(256))


def test_byte_decode_d12() -> None:
    assert byte_decode(12, b"\x23\x61\x45" * 128) == [0x123, 0x456] * 128


def test_byte_decode_d12_modulus() -> None:
    """4095 mod 3329 = 766になることを確認する。"""
    result = byte_decode(12, b"\xff" * 384)

    assert result == [4095 % Q] * N


def test_byte_decode_d12_q() -> None:
    """係数がQの場合、0に剰余化されることを確認する。"""
    # 3329 = 0xD01
    data = b"\x01\x1d\xd0" * 128

    assert byte_decode(12, data) == [0] * N


@pytest.mark.parametrize("d", range(1, 13))
def test_byte_decode_zero(d: int) -> None:
    assert byte_decode(d, bytes(32 * d)) == [0] * N


@pytest.mark.parametrize("d", range(1, 13))
def test_byte_decode_range(d: int) -> None:
    rng = Random(0)
    data = rng.randbytes(32 * d)
    m = Q if d == 12 else 1 << d

    result = byte_decode(d, data)

    assert len(result) == N
    assert all(0 <= x < m for x in result)


@pytest.mark.parametrize("d", range(1, 13))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_encode_decode_roundtrip(d: int, seed: int) -> None:
    rng = Random(seed)
    m = Q if d == 12 else 1 << d
    f = [rng.randrange(m) for _ in range(N)]

    assert byte_decode(d, byte_encode(d, f)) == f


@pytest.mark.parametrize("d", range(1, 13))
def test_encode_decode_max_value(d: int) -> None:
    m = Q if d == 12 else 1 << d
    f = [m - 1] * N

    assert byte_decode(d, byte_encode(d, f)) == f


@pytest.mark.parametrize("d", range(1, 12))
def test_decode_encode_roundtrip(d: int) -> None:
    rng = Random(0)
    data = rng.randbytes(32 * d)

    assert byte_encode(d, byte_decode(d, data)) == data


def test_decode_encode_d12_noncanonical() -> None:
    """d=12では任意のバイト列に対して可逆とは限らない。"""
    data = b"\xff" * 384

    result = byte_encode(12, byte_decode(12, data))

    assert result != data
    assert byte_decode(12, result) == [766] * N


@pytest.mark.parametrize(
    ("d", "x", "expected"),
    [
        (1, 0, 0),
        (1, 832, 0),
        (1, 833, 1),
        (1, 1664, 1),
        (1, 1665, 1),
        (1, 2496, 1),
        (1, 2497, 0),
        (1, 3328, 0),
        (4, 0, 0),
        (4, 100, 0),
        (4, 200, 1),
        (4, 832, 4),
        (4, 1664, 8),
        (4, 2496, 12),
        (4, 3328, 0),
    ],
)
def test_compress(d: int, x: int, expected: int) -> None:
    assert compress(d, x) == expected


@pytest.mark.parametrize(
    ("d", "y", "expected"),
    [
        (1, 0, 0),
        (1, 1, 1665),
        (4, 0, 0),
        (4, 1, 208),
        (4, 4, 832),
        (4, 8, 1665),
        (4, 12, 2497),
        (4, 15, 3121),
    ],
)
def test_decompress(d: int, y: int, expected: int) -> None:
    assert decompress(d, y) == expected


def round_half_up(x: Fraction) -> int:
    """有理数を最近接整数へ丸める。中間値は大きい方へ。"""
    return (x + Fraction(1, 2)).__floor__()


@pytest.mark.parametrize("d", range(1, 12))
def test_compress_exhaustive(d: int) -> None:
    """すべてのx in Z_qについて仕様と一致することを確認する。"""
    m = 1 << d

    for x in range(Q):
        expected = round_half_up(Fraction(m * x, Q)) % m
        result = compress(d, x)

        assert result == expected, (d, x)
        assert 0 <= result < m


@pytest.mark.parametrize("d", range(1, 12))
def test_decompress_exhaustive(d: int) -> None:
    """すべてのy in Z_(2^d)について仕様と一致することを確認する。"""
    m = 1 << d

    for y in range(m):
        expected = round_half_up(Fraction(Q * y, m))
        result = decompress(d, y)

        assert result == expected, (d, y)
        assert 0 <= result < Q


@pytest.mark.parametrize("d", range(1, 12))
def test_decompress_compress_roundtrip(d: int) -> None:
    for y in range(1 << d):
        assert compress(d, decompress(d, y)) == y, (d, y)


def modular_distance(x: int, y: int) -> int:
    return min((x - y) % Q, (y - x) % Q)


@pytest.mark.parametrize("d", range(1, 12))
def test_compress_decompress_error_bound(d: int) -> None:
    bound = Fraction(Q, 1 << (d + 1)) + Fraction(1, 2)

    for x in range(Q):
        restored = decompress(d, compress(d, x))
        error = modular_distance(x, restored)

        assert error <= bound, (d, x, restored, error)
