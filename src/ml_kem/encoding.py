from .params import N, Q


def bits_to_bytes(b: list[int]) -> bytes:
    """FIPS 203 Algorithm 3 (BitsToBytes).

    ビット列をリトルエンディアンの順序でバイト列に変換する。
    len(b) % 8 == 0を仮定している。
    """
    ret: list[int] = []

    for i in range(0, len(b), 8):
        ret.append(sum(b[i + j] << j for j in range(8)))

    return bytes(ret)


def bytes_to_bits(b: bytes) -> list[int]:
    """FIPS 203 Algorithm 4 (BytesToBits)."""
    return [(x >> j) & 1 for x in b for j in range(8)]


def byte_encode(d: int, f: list[int]) -> bytes:
    """FIPS 203 Algorithm 5 (ByteEncode).

    各整数をdビットで表現し、下位ビット順に
    隙間なくバイト列へ格納する。
    """
    b = [0] * (len(f) * d)

    for i, a in enumerate(f):
        for j in range(d):
            b[i * d + j] = a % 2
            a = (a - b[i * d + j]) >> 1

    return bits_to_bytes(b)


def byte_decode(d: int, b: bytes) -> list[int]:
    """FIPS 203 Algorithm 6 (ByteDecode).

    バイト列からdビットずつ整数を復元する。
    d=12の場合はmod Qで剰余化する。
    """
    a: list[int] = []
    bits = bytes_to_bits(b)
    m = Q if d == 12 else 1 << d

    for i in range(N):
        a.append(sum(bits[i * d + j] << j for j in range(d)) % m)

    return a


def compress(d: int, x: int) -> int:
    """FIPS 203 Equation (4.7).

    Z_qの要素をZ_(2^d)の要素に圧縮する。
    """
    return (((x << (d + 1)) + Q) // (2 * Q)) % (1 << d)


def decompress(d: int, y: int) -> int:
    """FIPS 203 Equation (4.8).

    Z_(2^d)の要素をZ_qの要素に伸長する。
    """
    return ((2 * Q * y) + (1 << d)) // (1 << (d + 1))
