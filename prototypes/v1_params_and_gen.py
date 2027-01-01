# Official parameters for FIPS 203 ML-KEM-768
# Implemented after https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf
import secrets

from mlkem_simplified.encoding import BitsToBytes, BytesToBits
from mlkem_simplified.hashing import PRF, G, H, J
from mlkem_simplified.params import ETA1, SEED_BYTES, K


def create_seeds() -> tuple[bytes, bytes, bytes, bytes]:
    """Creates random bytes for d, z and creates based on d the public
    seeds for matrix A and the private seeds for s and e"""
    d = secrets.token_bytes(SEED_BYTES)  # 32 random bytes for d
    z = secrets.token_bytes(SEED_BYTES)  # 32 random bytes for z
    rho, sigma = G(d + bytes([K]))  # d || k
    return d, z, rho, sigma


def test_nist() -> None:
    d = bytes.fromhex(
        "E582B7D75E6C80B05AE392A1FC9F7153B12390FD99930368CC67A768BAEBC8A0"
    )
    rho_expected = bytes.fromhex(
        "6473D3C159D3AFB4B687B40DFBF371A9C2644B605187B71A14BC4C8678FE8247"
    )
    rho, _ = G(d + bytes([K]))
    assert rho == rho_expected, "rho mismatch"
    assert len(PRF(ETA1, bytes(32), 0)) == 128
    assert len(J(b"")) == 32 and len(H(b"")) == 32
    print("NIST test passed!")


def test_bits_bytes() -> None:
    # FIPS 203, 4.2.1: 11010001 -> 2^0 + 2^1 + 2^3 + 2^7 = 139
    bits = [1, 1, 0, 1, 0, 0, 0, 1]
    assert BitsToBytes(bits) == bytes([139])
    assert BytesToBits(bytes([139])) == bits

    data = bytes(range(256))
    assert BitsToBytes(BytesToBits(data)) == data


if __name__ == "__main__":
    test_nist()
    test_bits_bytes()
    d, z, rho, sigma = create_seeds()
    print(f"d: {d.hex()}")
    print(f"z: {z.hex()}")
    print(f"rho: {rho.hex()}")  # public seed for A matrix
    print(f"sigma: {sigma.hex()}")  # private seed for s and e
