# Official Sampling Algorithms based on FIPS 203
# Reference: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf


from .encoding import BytesToBits
from .hashing import XOF
from .params import q


def SampleNTT(B: bytes) -> list[int]:
    """
    Algorithm 7: Takes a 32-byte seed and two indices as input and outputs a pseudorandom element of 𝑇_𝑞. Used for sampling the public matrix A with the seed rho.

    Args:
        B (bytes): 34-byte input consisting of a 32-byte seed (rho) concatenated with two 1-byte matrix indices.

    Returns:
        list[int]: List of 256 coefficients (in the NTT domain) in Z_q.

    Raises:
        ValueError: If len(B) != 34.
    """
    if len(B) != 34:
        raise ValueError("Input bytes must be 34 bytes long")

    ctx = XOF.Init()
    ctx = XOF.Absorb(ctx, B)

    a = [0] * 256
    j = 0

    while j < 256:
        # 3 bytes = 24 bits, unpacked into two 12-bit candidates in [0, 4095]
        ctx, C = XOF.Squeeze(ctx, 3)

        d1 = C[0] + 256 * (C[1] % 16)  # 0 ≤ 𝑑1 < 2^12
        d2 = C[1] // 16 + 16 * C[2]  # 0 ≤ 𝑑2 < 2^12

        # rejection sampling to avoid bias, only accept candidates in [0, 3328]
        if d1 < 3329:
            a[j] = d1
            j += 1

        # guard if 256 coefficients have already been sampled
        if d2 < 3329 and j < 256:
            a[j] = d2
            j += 1

    return a


def SamplePolyCBD(B: bytes, eta: int) -> list[int]:
    """
    Algorithm 8: Takes a seed as input and outputs a pseudorandom sample from the distribution D_𝜂(𝑅_𝑞). Used for sampling the secret and error polynomials with the seed sigma or randomness r.

    Args:
        B (bytes): A (64 * eta)-byte array (to provide 2 * eta bits per coefficient for 256 coefficients).
        eta (int): Parameter for CBD (+-eta), should be 2 or 3.

    Returns:
        list[int]: List of 256 coefficients in Z_q, with values in [-eta, eta] mod q.

    Raises:
        ValueError: If len(B) != 64 * eta.
    """
    if len(B) != 64 * eta:
        raise ValueError("Input bytes must be 64 * eta bytes long")

    b = BytesToBits(B)
    f = [0] * 256  # N = 256

    for i in range(256):
        x = sum(b[2 * i * eta + j] for j in range(eta))  # 0 ≤ 𝑥 ≤ 𝜂
        y = sum(b[2 * i * eta + eta + j] for j in range(eta))  # 0 ≤ 𝑦 ≤ 𝜂
        f[i] = (x - y) % q  # 0 ≤ 𝑓[𝑖] ≤ 𝜂 or 𝑞 − 𝜂 ≤ 𝑓[𝑖] ≤ 𝑞 − 1

    return f
