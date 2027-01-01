from .params import ZETA, q


def BitRev7(i: int) -> int:
    """Bit-reverse the unsigned 7-bit value of i (0 <= i < 128)."""
    # Created by: Claude Opus 5.5
    return int(f"{i:07b}"[::-1], 2)


# Created by: Claude Opus 5.5
# 𝜁^BitRev7(𝑖) mod 𝑞, used in Algorithm 9 and 10 (Appendix A, first table)
ZETAS = [pow(ZETA, BitRev7(i), q) for i in range(128)]
# 𝜁^(2·BitRev7(𝑖)+1) mod 𝑞, used in Algorithm 11 (Appendix A, second table)
GAMMAS = [pow(ZETA, 2 * BitRev7(i) + 1, q) for i in range(128)]


def NTT(f: list[int]) -> list[int]:
    """
    Algorithm 9: Computes the NTT representation 𝑓_hat of the given polynomial 𝑓 ∈ 𝑅_𝑞

    Args:
        f(list): the coefficients of the input polynomial

    Returns:
        list: the coefficients of the NTT of the input polynomial
    """
    # Coauthored by: Claude Opus 5.5
    # will compute in place on a copy of input array
    f_hat = f.copy()
    i = 1
    length = 128  # len in FIPS 203
    while length >= 2:
        for start in range(0, 256, 2 * length):
            # zeta ← 𝜁^BitRev_7(𝑖) mod 𝑞
            zeta = ZETAS[i]
            i += 1
            for j in range(start, start + length):
                # 𝑡 ← zeta ⋅ 𝑓_hat[𝑗 + len]
                t = zeta * f_hat[j + length] % q
                # 𝑓_hat[𝑗 + len] ← 𝑓_hat[𝑗] − 𝑡
                f_hat[j + length] = (f_hat[j] - t) % q
                # 𝑓_hat[𝑗] ← 𝑓_hat[𝑗] + 𝑡
                f_hat[j] = (f_hat[j] + t) % q

        length //= 2

    return f_hat


def INTT(f_hat: list[int]) -> list[int]:
    """
    Algorithm 10: Computes the polynomial 𝑓 ∈ 𝑅_𝑞 that corresponds to the given NTT representation 𝑓_hat ∈ 𝑇_𝑞

    Args:
        f_hat(list): the coefficients of input NTT representation

    Returns:
        list: the coefficients of the inverse NTT of the input
    """
    # Coauthored by: Claude Opus 5.5
    # will compute in place on a copy of input array
    f = f_hat.copy()
    i = 127
    length = 2
    while length <= 128:
        for start in range(0, 256, 2 * length):
            # zeta ← 𝜁^BitRev7(𝑖) mod 𝑞
            zeta = ZETAS[i]
            i -= 1
            for j in range(start, start + length):
                # 𝑡 ← 𝑓[𝑗]
                t = f[j]
                # 𝑓[𝑗] ← 𝑡 + 𝑓[𝑗 + len]
                f[j] = (t + f[j + length]) % q
                # 𝑓[𝑗 + len] ← zeta · (𝑓[𝑗 + len] − 𝑡)
                f[j + length] = zeta * (f[j + length] - t) % q
        length *= 2

    # multiply every entry by 3303 ≡ 128^−1 mod 𝑞
    # 𝑓 ← 𝑓 · 3303 mod 𝑞
    f = [x * 3303 % q for x in f]
    return f


def BaseCaseMultiply(a0: int, a1: int, b0: int, b1: int, gamma: int) -> tuple[int, int]:
    """
    Algorithm 12: Computes the product of two degree-one polynomials with respect to a quadratic modulus.

    Args:
        a0, a1 (int): the coefficients of a0 + a1·X
        b0, b1 (int): the coefficients of b0 + b1·X
        gamma (int): the modulus is X² − gamma

    Returns:
        tuple[int, int]: the coefficients of the product of the two polynomials
    """
    # 𝑐0 ← 𝑎0·𝑏0 + 𝑎1·𝑏1·𝛾
    c0 = (a0 * b0 + a1 * b1 * gamma) % q
    # 𝑐1 ← 𝑎0·𝑏1 + 𝑎1·𝑏0
    c1 = (a0 * b1 + a1 * b0) % q
    # return (𝑐0, 𝑐1)
    return c0, c1


def MultiplyNTTs(f_hat: list[int], g_hat: list[int]) -> list[int]:
    """
    Algorithm 11: Computes the product (in the ring 𝑇_𝑞) of two NTT representations.

    Args:
        f_hat, g_hat (list[int]): the coefficients of two NTT representations

    Returns:
        list[int]: the coefficients of the product of the inputs
    """
    # Coauthored by: Claude Opus 5.5
    h_hat = [0] * 256
    # for (𝑖 ← 0; 𝑖 < 128; 𝑖++)
    for i in range(128):
        # (h_hat[2𝑖], h_hat[2𝑖+1]) ← BaseCaseMultiply(f_hat[2𝑖],
        #   f_hat[2𝑖+1], g_hat[2𝑖], g_hat[2𝑖+1], 𝜁^(2·BitRev7(𝑖)+1))
        #   𝜁^(2·BitRev7(𝑖)+1) is precomputed as GAMMAS[𝑖] (Appendix A)
        h_hat[2 * i], h_hat[2 * i + 1] = BaseCaseMultiply(
            f_hat[2 * i],
            f_hat[2 * i + 1],
            g_hat[2 * i],
            g_hat[2 * i + 1],
            GAMMAS[i],
        )
    # return h_hat
    return h_hat
