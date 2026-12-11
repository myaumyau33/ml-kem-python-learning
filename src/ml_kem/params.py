from dataclasses import dataclass
from typing import Final

N: Final = 256  # 多項式の係数数
Q: Final = 3329  # 法 2^8 * 13 + 1
ZETA: Final = 17  # 原始256乗根
SHARED_SECRET_SIZE: Final = 32  # 共有鍵のサイズ (bytes)


@dataclass(frozen=True)
class ParameterSet:
    k: int  # 多項式ベクトルの次元
    eta1: int  # CBDの分布パラメータ
    eta2: int  # CBDの分布パラメータ
    du: int  # uの係数あたりの圧縮後ビット数 (bits)
    dv: int  # vの係数あたりの圧縮後ビット数 (bits)

    @property
    def encapsulation_key_size(self) -> int:
        """カプセル化鍵のサイズ (bytes)"""
        return 384 * self.k + 32

    @property
    def decapsulation_key_size(self) -> int:
        """デカプセル化鍵のサイズ (bytes)"""
        return 768 * self.k + 96

    @property
    def ciphertext_size(self) -> int:
        """暗号文のサイズ (bytes)"""
        return 32 * (self.du * self.k + self.dv)


ML_KEM_512: Final = ParameterSet(2, 3, 2, 10, 4)
ML_KEM_768: Final = ParameterSet(3, 2, 2, 10, 4)
ML_KEM_1024: Final = ParameterSet(4, 2, 2, 11, 5)


def validate_parameter_set(params: ParameterSet) -> None:
    if params not in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
        raise ValueError("Invalid ParameterSet")
