# Encpasulation =

import secrets

from mlkem_simplified.encoding import ByteDecode, ByteEncode
from mlkem_simplified.hashing import PRF, G, H
from mlkem_simplified.params import ETA1, SEED_BYTES, K, n, q
from mlkem_simplified.sample import SampleNTT, SamplePolyCBD


def show_vec(
    name: str, vec: list[list[int]], n: int = 8, centered: bool = False
) -> None:
    # Created by: Claude Opus 5.5
    for i, poly in enumerate(vec):
        if centered:  # small values: show as [-eta, eta] instead of 3327, 3328
            poly = [c - q if c > q // 2 else c for c in poly]
        print(f"{name}[{i}]  {poly[:n]} ... {poly[-2:]}")


def ML_KEM_KeyGen() -> tuple[bytes, bytes]:
    """
    Algorithm 19: Generates an encapsulation key and a corresponding decapsulation key.

    Returns:
        tuple[bytes, bytes]: encapsulation key (ek) and decapsulation key (dk
    """
    # d = keygen seed
    d = secrets.token_bytes(SEED_BYTES)  # 𝑑 is 32 random bytes
    z = secrets.token_bytes(SEED_BYTES)  # 𝑧 is 32 random bytes

    if d is None or z is None:
        raise ValueError("Random bit generation failed.")

    ek, dk = ML_KEM_KeyGen_internal(d, z)  # run internal key generation algorithm
    return ek, dk


def ML_KEM_KeyGen_internal(d: bytes, z: bytes) -> tuple[bytes, bytes]:
    """
    Algorithm 17: Uses randomness to generate an encapsulation key and a corresponding decapsulation key.

    Args:
        d (bytes): 32 random bytes
        z (bytes): 32 random bytes

    Returns:
        tuple[bytes, bytes]: encapsulation key (ek) and decapsulation key (dk)
    """
    ek, dk_pke = K_PKE_KeyGen(d)  # run key generation for K-PKE
    # dk ← (dkPKE‖ek‖H(ek)‖𝑧)
    dk = dk_pke + ek + H(ek) + z  # KEM decaps key includes PKE decryption key
    return ek, dk


def K_PKE_KeyGen(d: bytes) -> tuple[bytes, bytes]:
    """
    Algorithm 13: Uses randomness to generate an encryption key and a corresponding decryption key.

    Args:
        d (bytes): 32 random bytes

    Returns:
        tuple[bytes, bytes]: encryption key (ek_pke) and decryption key (dk_pke)
    """
    # (𝜌, 𝜎) ← G(𝑑‖𝑘)
    rho, sigma = G(
        d + bytes([K])
    )  # expand 32+1 bytes to two pseudorandom 32-byte seeds

    N = 0  # counter N (not n which is the integer 256)

    # generate matrix A_hat ∈ (ℤ_𝑞 ^256)^𝑘×𝑘
    A_hat = []
    for i in range(K):
        row = []
        for j in range(K):
            # 𝐀_hat[𝑖, 𝑗] ← SampleNTT(𝜌‖𝑗‖𝑖)
            poly = SampleNTT(
                rho + bytes([j, i])
            )  # 𝑗 and 𝑖 are bytes 33 and 34 of the input
            row.append(poly)
        A_hat.append(row)

    # generate s ∈ (ℤ_𝑞 ^256)^𝑘
    s = []
    for _ in range(K):
        # 𝐬[𝑖] ∈ ℤ_𝑞 ^256 sampled from CBD
        s.append(
            SamplePolyCBD(PRF(ETA1, sigma, N), ETA1)
        )  # SamplePolyCBD_𝜂₁(PRF_𝜂₁(𝜎,N)
        N += 1

    # generate e ∈ (ℤ_𝑞 ^256)^𝑘
    e = []
    for _ in range(K):
        # 𝐞[𝑖] ∈ ℤ_𝑞 ^256 sampled from CBD
        e.append(
            SamplePolyCBD(PRF(ETA1, sigma, N), ETA1)
        )  # SamplePolyCBD_𝜂₁(PRF_𝜂₁(𝜎,N)
        N += 1

    # TODO: NTT
    # s_hat: run NTT 𝑘 times (once for each coordinate of 𝐬)
    # e_hat: run NTT 𝑘 times
    s_hat = s  # placeholder for NTT(s)
    e_hat = e  # placeholder for NTT(e)

    # TODO: NTT
    # t_hat ← A_hat * s_hat + e_hat
    # noisy linear system in NTT domain
    t_hat = []
    for i in range(K):
        acc = [0] * n
        for j in range(K):
            acc = poly_add(
                acc, poly_mul(A_hat[i][j], s_hat[j])
            )  # 𝐀_hat[𝑖, 𝑗] * 𝐬_hat[𝑗]
        t_hat.append(poly_add(acc, e_hat[i]))  # + 𝐞_hat

    ek_pke = (
        b"".join(ByteEncode(t_i, 12) for t_i in t_hat) + rho
    )  # ek_pke = ByteEncode12(t_hat) || rho
    dk_pke = b"".join(
        ByteEncode(s_i, 12) for s_i in s_hat
    )  # dk_pke = ByteEncode12(s_hat)
    return ek_pke, dk_pke


def poly_mul(a: list[int], b: list[int]) -> list[int]:
    # TODO: placeholder swap later
    return [(x * y) % q for x, y in zip(a, b)]


def poly_add(a: list[int], b: list[int]) -> list[int]:
    # simple addition with modulo Q
    return [(x + y) % q for x, y in zip(a, b)]


def parse_ek(ek: bytes) -> tuple[list[list[int]], bytes]:
    t = [ByteDecode(ek[384 * i : 384 * (i + 1)], 12) for i in range(K)]
    rho = ek[384 * K :]
    return t, rho


if __name__ == "__main__":
    ek, dk = ML_KEM_KeyGen()
    t, rho = parse_ek(ek)
    s = [ByteDecode(dk[384 * i : 384 * (i + 1)], 12) for i in range(K)]
    show_vec("t", t)
    show_vec("s", s, centered=True)

    print(f"\nPublic key (ek, {len(ek)} B):")

    print(f"t      {len(ek) - 32} B")
    print(f"rho    {ek[-32:].hex()}")

    print(f"\nPrivate key (dk, {len(dk)} B):")
    print(f"dk_pke {len(dk) - len(ek) - 64} B")
    print(f"ek     {len(ek)} B")
    print(f"H(ek)  {H(ek).hex()}")
    print(f"z      {dk[-32:].hex()}")
