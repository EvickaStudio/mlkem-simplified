# Encpasulation =


import secrets

from mlkem_simplified.encoding import ByteDecode, ByteEncode, Decompress
from mlkem_simplified.hashing import PRF, G, H
from mlkem_simplified.ml_kem import KeyGen, check_ek
from mlkem_simplified.params import ETA1, ETA2, SEED_BYTES, K, n, q
from mlkem_simplified.poly import poly_add, poly_mul
from mlkem_simplified.sample import SampleNTT, SamplePolyCBD


def show_vec(
    name: str, vec: list[list[int]], n: int = 8, centered: bool = False
) -> None:
    # Created by: Claude Opus 5.5
    for i, poly in enumerate(vec):
        if centered:  # small values: show as [-eta, eta] instead of 3327, 3328
            poly = [c - q if c > q // 2 else c for c in poly]
        print(f"{name}[{i}]  {poly[:n]} ... {poly[-2:]}")


def parse_ek(ek: bytes) -> tuple[list[list[int]], bytes]:
    t = [ByteDecode(ek[384 * i : 384 * (i + 1)], 12) for i in range(K)]
    rho = ek[384 * K :]
    return t, rho


def ml_kem_encaps(ek: bytes) -> tuple[bytes, bytes]:
    """
    Algorithm 20: Uses the encapsulation key to generate a shared secret key and an associated ciphertext.

    Args:
        ek (bytes): encapsulation key

    Returns:
        tuple[bytes, bytes]: shared secret key (K) and ciphertext (c)
    """
    if not check_ek(ek):
        raise ValueError("Encapsulation key check failed.")

    m = secrets.token_bytes(SEED_BYTES)  # 𝑚 is 32 random bytes

    if m is None:
        raise ValueError("Random bit generation failed.")

    # run internal encapsulation algorithm
    return ml_kem_encaps_internal(ek, m)


def ml_kem_encaps_internal(ek: bytes, m: bytes) -> tuple[bytes, bytes]:
    """
    Algorithm 17: Uses the encapsulation key and randomness to generate a key and an associated ciphertext.

    Args:
        ek (bytes): encapsulation key
        m (bytes): 32 random bytes

    Returns:
        tuple[bytes, bytes]: shared secret key (K) and ciphertext (c)
    """
    # (𝐾, 𝑟) ← G(𝑚‖H(ek))
    shared_key, r = G(m + H(ek))  # derive shared secret key 𝐾 and randomness 𝑟

    # 𝑐 ← K-PKE.Encrypt(ek, 𝑚, 𝑟)
    c = k_pke_encrypt(ek, m, r)  # encrypt 𝑚 using K-PKE with randomness 𝑟
    return shared_key, c


def k_pke_encrypt(ek_pke: bytes, m: bytes, r: bytes) -> bytes:
    """
    Algorithm 14: Uses the encryption key to encrypt a plaintext message using the randomness 𝑟.

    Args:
        ek_pke (bytes): encryption key
        m (bytes): 32 byte message
        r (bytes): 32 bytes randomness

    Returns:
        bytes: ciphertext
    """
    N = 0  # counter N (not n which is the integer 256)

    # 𝐭_hat ← ByteDecode_12(ek_PKE[0 : 384𝑘])  run ByteDecode_12 𝑘 times
    t_hat = [ByteDecode(ek_pke[384 * i : 384 * (i + 1)], 12) for i in range(K)]

    # 𝜌 ← ek_PKE[384𝑘 : 384𝑘 + 32]
    rho = ek_pke[384 * K : 384 * K + 32]  # extract 32-byte seed from ek_PKE

    # re-generate matrix 𝐀 ∈ (ℤ_𝑞 ^256)^𝑘×𝑘 sampled in Alg. 13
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

    # generate 𝐲 ∈ (ℤ_𝑞 ^256)^𝑘 (with eta1/η1)
    y = []
    for _ in range(K):
        # 𝐲[𝑖] ∈ ℤ_𝑞 ^256 sampled from CBD
        y.append(SamplePolyCBD(PRF(ETA1, r, N), ETA1))
        N += 1

    # generate e1 ∈ (ℤ_𝑞 ^256)^𝑘 (with eta2/η2)
    e1 = []
    for _ in range(K):
        # 𝐞1[𝑖] ∈ ℤ_𝑞 ^256 sampled from CBD
        e1.append(SamplePolyCBD(PRF(ETA2, r, N), ETA2))
        N += 1

    # sample e2 ∈ ℤ_𝑞 ^256 from CBD (with eta2/η2)
    e2 = SamplePolyCBD(PRF(ETA2, r, N), ETA2)

    # TODO: NTT
    y_hat = y  # placeholder for NTT(y)

    # TODO: NTT^-1
    # 𝐮 ← NTT^−1(A_hat⊺ ∘ 𝐲_hat) + 𝐞𝟏

    u = []
    for i in range(K):
        acc = [0] * n
        for j in range(K):
            acc = poly_add(acc, poly_mul(A_hat[j][i], y_hat[j]))
        u.append(poly_add(acc, e1[i]))

    # 𝜇 ← Decompress_1(ByteDecode_1(𝑚))
    mu = [Decompress(b, 1) for b in ByteDecode(m, 1)]

    # TODO: NTT^-1
    # 𝑣 ← NTT^−1(𝐭_hat⊺ ∘ 𝐲_hat) + 𝑒2 + 𝜇
    v = [0] * n
    for j in range(K):
        # t_hat transposed ∘ y_hat
        v = poly_add(v, poly_mul(t_hat[j], y_hat[j]))
    v = poly_add(poly_add(v, e2), mu)  # + 𝑒2 + 𝜇

    # no compression here, so du = dv = 12
    c1 = b"".join(ByteEncode(u_i, 12) for u_i in u)
    c2 = ByteEncode(v, 12)

    # 𝑐 ← (𝑐1‖𝑐2)
    return c1 + c2


if __name__ == "__main__":
    ek, dk = KeyGen()
    shared_key, c = ml_kem_encaps(ek)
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

    print("\nEncaps")
    print(f"K      {shared_key.hex()}")
    print(f"c      {len(c)} B  (u {384 * K} B + v 384 B)")
