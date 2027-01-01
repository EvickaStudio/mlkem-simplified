# Official cryptographic functions based on FIPS 203
# Reference: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf

from hashlib import sha3_256, sha3_512, shake_256

from Crypto.Hash import SHAKE128
from Crypto.Hash.SHAKE128 import SHAKE128_XOF


# 4.1 Cryptographic Functions
def G(c: bytes) -> tuple[bytes, bytes]:
    """
    Eq. 4.5: Takes one variable-length input and produces two 32-byte outputs by hashing the input with SHA3-512. Used to derive (rho, sigma) or (K, r).

    Args:
        c (bytes): Input bytes to be hashed.

    Returns:
        tuple[bytes, bytes]: Pair of two 32-byte digests (first half, second half)
    """
    output = sha3_512(c).digest()
    return output[:32], output[32:]


def H(s: bytes) -> bytes:
    """
    Eq. 4.4: Takes one variable-length input and produces a 32-byte output by hashing it with SHA3-256. Used to hash the encapsulation key ek.

    Args:
        s (bytes): Input bytes to be hashed.

    Returns:
        bytes: 32-byte digest.
    """
    return sha3_256(s).digest()


def J(s: bytes) -> bytes:
    """
    Eq. 4.4: Takes one variable-length input and produces a 32-byte output by hashing it with SHAKE-256. Used for implicit rejection in decapsulation.

    Args:
        s (bytes): Input bytes to be hashed.

    Returns:
        bytes: 32-byte digest.
    """
    return shake_256(s).digest(32)


def PRF(eta: int, s: bytes, b: int) -> bytes:
    """
    Eq. 4.3: Takes a 32-byte input and a 1-byte input and produces a (64 * eta)-byte output with SHAKE-256(s || b). Used for Centered Binomial Distribution (CBD) noise sampling.

    Args:
        eta (int): CBD parameter, must be 2 or 3.
        s (bytes): 32-byte secret seed.
        b (int): Domain-separation counter as a single byte (0 <= b < 256).

    Returns:
        bytes: A pseudorandom byte string of length 64 * eta.

    Raises:
        ValueError: If eta is not in {2, 3} or len(s) != 32.
    """
    if eta not in {2, 3} or len(s) != 32:
        raise ValueError("eta must be 2 or 3 and s must be 32 bytes long")
    return shake_256(s + bytes([b])).digest(64 * eta)


class XOF:
    """
    Eq. 4.6: Stateful streaming SHAKE128 interface (Init / Absorb / Squeeze) as specified in FIPS 203.

    Uses PyCryptodome's SHAKE128 instead of hashlib because hashlib does not support the required streaming.
    """

    @staticmethod
    def Init() -> SHAKE128_XOF:
        """
        Initialize a new SHAKE128 context

        Returns:
            SHAKE128_XOF: A new SHAKE128 context
        """
        return SHAKE128.new()

    @staticmethod
    def Absorb(ctx: SHAKE128_XOF, data: bytes) -> SHAKE128_XOF:
        """
        Absorb input bytes into the SHAKE128 context

        Args:
            ctx (SHAKE128_XOF): Active SHAKE128 context
            data (bytes): Input bytes to absorb.

        Returns:
            SHAKE128_XOF: The updated SHAKE128 context.
        """
        ctx.update(data)
        return ctx

    @staticmethod
    def Squeeze(ctx: SHAKE128_XOF, length: int) -> tuple[SHAKE128_XOF, bytes]:
        """
        Extract the next length bytes from the SHAKE128 output stream

        Args:
            ctx (SHAKE128_XOF): Active SHAKE128 context after absorbing input bytes
            length (int): Number of bytes to extract from the output stream

        Returns:
            tuple[SHAKE128_XOF, bytes]: Updated context and the extracted bytes.
        """
        return ctx, ctx.read(length)
