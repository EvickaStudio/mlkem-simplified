# Full ML-KEM implementation (still no NTT)
from mlkem_simplified.encoding import ByteDecode
from mlkem_simplified.hashing import H
from mlkem_simplified.ml_kem import MLKEM
from mlkem_simplified.params import ML_KEM_768, SML_KEM_768, k, q


def show_vec(
    name: str, vec: list[list[int]], n: int = 8, centered: bool = False
) -> None:
    # Created by: Claude Opus 5.5
    for i, poly in enumerate(vec):
        if centered:  # small values: show as [-eta, eta] instead of 3327, 3328
            poly = [c - q if c > q // 2 else c for c in poly]
        print(f"{name}[{i}]  {poly[:n]} ... {poly[-2:]}")


def parse_ek(ek: bytes) -> tuple[list[list[int]], bytes]:
    t = [ByteDecode(ek[384 * i : 384 * (i + 1)], 12) for i in range(k)]
    rho = ek[384 * k :]
    return t, rho


if __name__ == "__main__":
    s_kem = MLKEM(SML_KEM_768)
    ek, dk = s_kem.keygen()
    assert s_kem.check_keypair(ek, dk)
    shared_key, c = s_kem.encaps(ek)
    shared_key_2 = s_kem.decaps(dk, c)
    t, rho = parse_ek(ek)
    s = [ByteDecode(dk[384 * i : 384 * (i + 1)], 12) for i in range(k)]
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
    print(f"c      {len(c)} B  (u {384 * k} B + v 384 B)")

    print("\nDecaps")
    print(f"K'     {shared_key_2.hex()}")
    assert shared_key_2 == shared_key

    kem = MLKEM(ML_KEM_768)
    ek, dk = kem.keygen()
    assert kem.check_keypair(ek, dk)
    shared_key, c = kem.encaps(ek)
    shared_key_2 = kem.decaps(dk, c)
    t, rho = parse_ek(ek)
    s = [ByteDecode(dk[384 * i : 384 * (i + 1)], 12) for i in range(k)]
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
    print(f"c      {len(c)} B  (u {384 * k} B + v 384 B)")

    print("\nDecaps")
    print(f"K'     {shared_key_2.hex()}")
    assert shared_key_2 == shared_key
