# Official Conversion Algorithms based on FIPS 203
# Reference: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf


import itertools

from .params import n, q


# 4.2.1 Conversion and Compression Algorithms
def BitsToBytes(b: list[int]) -> bytes:
    """
    Algorithm 3: Converts a bit array (of a length that is a multiple of eight) into an array of bytes

    Args:
        b (list[int]): Bit array with elements 0 or 1, length must be a multiple of 8

    Returns:
        bytes: Byte array of length len(b) // 8
    """
    # Coauthored by: Claude Opus 5.5
    assert len(b) % 8 == 0
    B = bytearray(len(b) // 8)
    for i in range(len(b)):
        B[i // 8] += b[i] * 2 ** (i % 8)
    return bytes(B)


def BytesToBits(B: bytes) -> list[int]:
    """
    Algorithm 4: Performs the inverse of BitsToBytes, converting a byte array into a bit array.

    Args:
        B (bytes): Input byte array

    Returns:
        list[int]: Bit array of length 8 * len(B)
    """
    # Coauthored by: Claude Opus 5.5
    C = bytearray(B)
    b = [0] * (8 * len(B))
    # convert each byte to its bit representation
    for i, j in itertools.product(range(len(B)), range(8)):
        b[8 * i + j] = C[i] % 2
        C[i] //= 2
    return b


def ByteEncode(F: list[int], d: int) -> bytes:
    """
    Algorithm 5: Encodes an array of d-bit integers into a byte array for 1 <= d <= 12

    Args:
        F (list[int]): Array of length n (256)
        d (int): Bit-width per integer (1 <= d <= 12)

    Returns:
        bytes: Byte array of length 32 * d
    """
    # Coauthored by: Claude Opus 5.5
    assert 1 <= d <= 12 and len(F) == n
    b = [0] * (n * d)
    for i in range(n):
        a = F[i]
        for j in range(d):
            b[i * d + j] = a % 2
            a = (a - b[i * d + j]) // 2
    return BitsToBytes(b)


def ByteDecode(B: bytes, d: int) -> list[int]:
    """
    Algorithm 6: Decodes a byte array into an array of d-bit integers for 1 <= d <= 12

    Args:
        B (bytes): Byte array of length 32 * d
        d (int): Bit-width per integer (1 <= d <= 12)

    Returns:
        list[int]: array of length n (256) with elements in [0, 2^d - 1] for d < 12, or reduced modulo q ([0, q-1]) for d = 12
    """
    # Coauthored by: Claude Opus 5.5
    assert 1 <= d <= 12 and len(B) == 32 * d
    # For d = 12, encoded values are elements in Z_q, so reduce mod q
    m = 2**d if d < 12 else q
    b = BytesToBits(B)
    F = [0] * n
    for i in range(n):
        F[i] = sum(b[i * d + j] * 2**j for j in range(d)) % m
    return F


def Compress(x: int, d: int) -> int:
    """
    Eq. 4.7: Compresses an integer x modulo q into a d-bit integer, round((2^d / q) * x) mod 2^d for 1 <= d < 12

    Args:
        x (int): Element in Z_q
        d (int): Target bit-width (1 <= d < 12)

    Returns:
        int: Compressed integer in [0, 2^d - 1]
    """
    # Coauthored by: Claude Opus 5.5
    assert 1 <= d < 12
    return ((x << d) + q // 2) // q % (1 << d)


def Decompress(y: int, d: int) -> int:
    """
    Eq. 4.8: Decompresses a d-bit integer y into an integer modulo q, round((q / 2^d) * y) for 1 <= d < 12

    Args:
        y (int): Compressed integer in [0, 2^d - 1]
        d (int): Bit-width of the compressed integer y (1 <= d < 12)

    Returns:
        int: Decompressed element in Z_q
    """
    # Coauthored by: Claude Opus 5.5
    assert 1 <= d < 12
    return (q * y + (1 << (d - 1))) >> d
