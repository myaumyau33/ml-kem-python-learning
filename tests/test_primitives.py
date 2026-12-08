from hashlib import sha3_256, sha3_512, shake_128, shake_256

import pytest

from ml_kem.primitives import XOF, g, h, j, prf


@pytest.mark.parametrize("data", [b"", b"hello", bytes(range(256))])
def test_h(data: bytes) -> None:
    result = h(data)

    assert isinstance(result, bytes)
    assert len(result) == 32
    assert result == sha3_256(data).digest()


@pytest.mark.parametrize("data", [b"", b"hello", bytes(range(256))])
def test_g(data: bytes) -> None:
    first, second = g(data)

    assert isinstance(first, bytes)
    assert isinstance(second, bytes)
    assert len(first) == 32
    assert len(second) == 32
    assert first + second == sha3_512(data).digest()


@pytest.mark.parametrize("data", [b"", b"hello", bytes(range(256))])
def test_j(data: bytes) -> None:
    result = j(data)

    assert isinstance(result, bytes)
    assert len(result) == 32
    assert result == shake_256(data).digest(32)


@pytest.mark.parametrize("eta", [2, 3])
@pytest.mark.parametrize("counter", [0, 1, 127, 255])
def test_prf(eta: int, counter: int) -> None:
    seed = bytes(range(32))

    result = prf(eta, seed, counter)

    expected = shake_256(seed + counter.to_bytes(1, "little")).digest(64 * eta)

    assert isinstance(result, bytes)
    assert len(result) == 64 * eta
    assert result == expected


def test_prf_deterministic() -> None:
    seed = bytes(range(32))

    assert prf(2, seed, 0) == prf(2, seed, 0)


def test_prf_different_counters() -> None:
    seed = bytes(range(32))

    assert prf(2, seed, 0) != prf(2, seed, 1)


def test_prf_different_seeds() -> None:
    seed1 = bytes(32)
    seed2 = bytes([1] * 32)

    assert prf(2, seed1, 0) != prf(2, seed2, 0)


def test_prf_eta_prefix() -> None:
    """etaは出力長にのみ影響することを確認する。"""
    seed = bytes(range(32))

    short = prf(2, seed, 0)
    long = prf(3, seed, 0)

    assert short == long[:128]


@pytest.mark.parametrize("counter", [-1, 256])
def test_prf_invalid_counter(counter: int) -> None:
    with pytest.raises(ValueError):
        prf(2, bytes(32), counter)


def test_xof_empty_input() -> None:
    xof = XOF()

    assert xof.squeeze(32) == shake_128(b"").digest(32)


@pytest.mark.parametrize("length", [1, 3, 32, 168, 169, 1024])
def test_xof_squeeze(length: int) -> None:
    data = b"hello"

    xof = XOF()
    xof.absorb(data)

    result = xof.squeeze(length)

    assert isinstance(result, bytes)
    assert len(result) == length
    assert result == shake_128(data).digest(length)


def test_xof_multiple_absorb() -> None:
    xof = XOF()
    xof.absorb(b"hello")
    xof.absorb(b" ")
    xof.absorb(b"world")

    assert xof.squeeze(32) == shake_128(b"hello world").digest(32)


def test_xof_empty_absorb() -> None:
    xof = XOF()
    xof.absorb(b"hello")
    xof.absorb(b"")

    assert xof.squeeze(32) == shake_128(b"hello").digest(32)


def test_xof_sequential_squeeze() -> None:
    xof = XOF()
    xof.absorb(b"hello")

    expected = shake_128(b"hello").digest(9)

    assert xof.squeeze(3) == expected[:3]
    assert xof.squeeze(3) == expected[3:6]
    assert xof.squeeze(3) == expected[6:9]


@pytest.mark.parametrize(
    "lengths",
    [
        [1, 1, 1],
        [3, 3, 3],
        [16, 32, 64],
        [167, 1, 1],
        [168, 168, 168],
        [100, 200, 300],
    ],
)
def test_xof_split_squeeze(lengths: list[int]) -> None:
    data = bytes(range(32))

    xof = XOF()
    xof.absorb(data)

    expected = shake_128(data).digest(sum(lengths))

    offset = 0

    for length in lengths:
        result = xof.squeeze(length)

        assert len(result) == length
        assert result == expected[offset : offset + length]

        offset += length


def test_xof_squeeze_zero() -> None:
    xof = XOF()
    xof.absorb(b"hello")

    assert xof.squeeze(0) == b""
    assert xof.squeeze(3) == shake_128(b"hello").digest(3)


def test_xof_zero_squeeze_preserves_offset() -> None:
    xof = XOF()
    xof.absorb(b"hello")

    expected = shake_128(b"hello").digest(6)

    assert xof.squeeze(3) == expected[:3]
    assert xof.squeeze(0) == b""
    assert xof.squeeze(3) == expected[3:]


def test_xof_independent_instances() -> None:
    xof1 = XOF()
    xof2 = XOF()

    xof1.absorb(b"hello")
    xof2.absorb(b"hello")

    expected = shake_128(b"hello").digest(6)

    assert xof1.squeeze(3) == expected[:3]
    assert xof1.squeeze(3) == expected[3:]
    assert xof2.squeeze(6) == expected


def test_xof_different_inputs() -> None:
    xof1 = XOF()
    xof2 = XOF()

    xof1.absorb(b"hello")
    xof2.absorb(b"world")

    assert xof1.squeeze(32) != xof2.squeeze(32)


def test_xof_absorb_after_squeeze() -> None:
    xof = XOF()
    xof.absorb(b"hello")
    xof.squeeze(3)

    with pytest.raises(ValueError):
        xof.absorb(b"world")


def test_xof_negative_length() -> None:
    xof = XOF()

    with pytest.raises(ValueError):
        xof.squeeze(-1)


def test_xof_negative_length_preserves_state() -> None:
    xof = XOF()
    xof.absorb(b"hello")

    expected = shake_128(b"hello").digest(6)

    assert xof.squeeze(3) == expected[:3]

    with pytest.raises(ValueError):
        xof.squeeze(-1)

    assert xof.squeeze(3) == expected[3:]
