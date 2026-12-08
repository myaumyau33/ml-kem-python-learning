from hashlib import sha3_256, sha3_512, shake_128, shake_256


def h(s: bytes) -> bytes:
    """SHA3-256による32バイトのハッシュ値を返す"""
    return sha3_256(s).digest()


def g(s: bytes) -> tuple[bytes, bytes]:
    """SHA3-512の出力を32バイトずつに分割して返す"""
    digest = sha3_512(s).digest()
    return (digest[:32], digest[32:])


def j(s: bytes) -> bytes:
    """SHAKE256による32バイトの出力を返す"""
    return shake_256(s).digest(32)


def prf(eta: int, s: bytes, b: int) -> bytes:
    """SHAKE256を用いて64 * etaバイトの疑似ランダム列を生成する"""
    return shake_256(s + bytes([b])).digest(64 * eta)


class XOF:
    """SHAKE128による逐次読み出し可能なXOF"""

    def __init__(self) -> None:
        self._state = shake_128()
        self._offset = 0
        self._squeezing = False

    def absorb(self, data: bytes) -> None:
        """内部状態に入力データを吸収する"""
        if self._squeezing:
            raise ValueError("Cannot absorb after squeezing")

        self._state.update(data)

    def squeeze(self, length: int) -> bytes:
        """未取得の出力をlengthバイト読み出す"""
        if length < 0:
            raise ValueError("length must be non-negative")

        # hashlibは毎回先頭から出力するため、
        # 取得済みの部分をスライスで除外する
        ret = self._state.digest(self._offset + length)[self._offset :]

        self._offset += length
        self._squeezing = True

        return ret
