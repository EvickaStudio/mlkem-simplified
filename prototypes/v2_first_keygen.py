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


def create_seeds() -> tuple[bytes, bytes, bytes, bytes]:
    """Creates random bytes for d, z and creates based on d the public
    seeds for matrix A and the private seeds for s and e"""
    d = secrets.token_bytes(SEED_BYTES)  # 32 random bytes for d
    z = secrets.token_bytes(SEED_BYTES)  # 32 random bytes for z
    # rho = public seed for A matrix
    # sigma = private seed for s and e vectors
    # z = used in decaps for implicit rejection J(z || c)
    rho, sigma = G(d + bytes([K]))  # d || k
    return d, z, rho, sigma


def create_A(rho: bytes) -> list[list[int]]:
    # create kxk matrix based on rho
    A = []
    for i in range(K):
        row = []
        for j in range(K):
            poly = SampleNTT(rho + bytes([j, i]))  # rho || j || i
            row.append(poly)
        A.append(row)
    return A


def create_s_e(sigma: bytes) -> tuple[list[list[int]], list[list[int]]]:
    # create s and e vectors based on sigma using PRF with CBD sampling
    counter = 0
    s = []
    e = []

    for _ in range(K):
        s.append(SamplePolyCBD(PRF(ETA1, sigma, counter), ETA1))
        counter += 1

    for _ in range(K):
        e.append(SamplePolyCBD(PRF(ETA1, sigma, counter), ETA1))
        counter += 1

    return s, e


def poly_mul(a: list[int], b: list[int]) -> list[int]:
    # TODO: placeholder swap later
    return [(x * y) % q for x, y in zip(a, b)]


def poly_add(a: list[int], b: list[int]) -> list[int]:
    # simple addition with modulo q
    return [(x + y) % q for x, y in zip(a, b)]


def create_t(A, s, e) -> list[list[int]]:
    # t = A * s + e
    t = []
    for i in range(K):
        acc = [0] * n
        for j in range(K):
            acc = poly_add(acc, poly_mul(A[i][j], s[j]))
        t.append(poly_add(acc, e[i]))
    return t


def KeyGen(rho, z, s, t) -> tuple[bytes, bytes]:
    # ek is the public key, it contains the seed for creating a and the t vector
    # dk_pke is the private key for the inner PKE, contains only s (e is not needed anymore)
    # dk is the full ML-KEM private key, it contains (for decaps) ek for re-encryption,
    #   H(ek) cached for G(m' || h in decaps), z for implicit rejection
    ek = b"".join(ByteEncode(t_i, 12) for t_i in t) + rho  # ek = ByteEncode12(t) || rho
    dk_pke = b"".join(ByteEncode(s_i, 12) for s_i in s)  # dk_pke = ByteEncode12(s)
    dk = dk_pke + ek + H(ek) + z  # dk = dk_pke || ek || H(ek) || z
    return ek, dk


def parse_ek(ek: bytes) -> tuple[list[list[int]], bytes]:
    t = [ByteDecode(ek[384 * i : 384 * (i + 1)], 12) for i in range(K)]
    rho = ek[384 * K :]
    return t, rho


if __name__ == "__main__":
    d, z, rho, sigma = create_seeds()
    A = create_A(rho)
    s, e = create_s_e(sigma)
    t = create_t(A, s, e)
    ek, dk = KeyGen(rho, z, s, t)

    print("Seeds:")
    print(f"d      {d.hex()}")
    print(f"rho    {rho.hex()}")
    print(f"sigma  {sigma.hex()}")

    print("\nMatrix A (from rho):")
    for i, row in enumerate(A):
        show_vec(f"A[{i}]", row)

    print("\nNoise e (discarded after t):")
    show_vec("e", e, centered=True)

    # decode the keys back into coefficients
    t2, rho2 = parse_ek(ek)
    s2 = [ByteDecode(dk[384 * i : 384 * (i + 1)], 12) for i in range(K)]
    assert t2 == t and rho2 == rho and s2 == s

    print(f"\nPublic key (ek, {len(ek)} B):")
    show_vec("t", t2)
    print(f"rho    {rho2.hex()}")

    print(f"\nPrivate key (dk, {len(dk)} B):")
    show_vec("s", s2, centered=True)
    print(f"H(ek)  {dk[-64:-32].hex()}")
    print(f"z      {dk[-32:].hex()}")
