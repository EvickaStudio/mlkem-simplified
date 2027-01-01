# ML-KEM entry point with top level algorithms and input checks
# Reference: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf
import secrets

from .encoding import ByteDecode, ByteEncode
from .hashing import G, H, J
from .k_pke import KPKE
from .params import SEED_BYTES, SML_KEM_768, ParameterSet


class MLKEM:
    """
    ML-KEM (FIPS 203) build on top of K-PKE with FO transform.
    """

    def __init__(self, params: ParameterSet = SML_KEM_768) -> None:
        """
        Initializes an ML-KEM instance for a given parameter set.

        Args:
            params (ParameterSet): ML-KEM parameter set, default is SML_KEM_768.
        """
        self.params = params
        self.pke = KPKE(params)

    def keygen(self) -> tuple[bytes, bytes]:
        """
        Algorithm 19: Generates an encapsulation key (ek) and a corresponding decapsulation key (dk).

        Returns:
            tuple[bytes, bytes]: encapsulation key (ek) and decapsulation key (dk) where len(ek) = 384 * k + 32 and len(dk) = 768 * k + 96.

        Raises:
            ValueError: If random bit generation fails.
        """
        # d = K-PKE key generation seed, z = implicit rejection secret
        d = secrets.token_bytes(SEED_BYTES)  # 𝑑 is 32 random bytes
        z = secrets.token_bytes(SEED_BYTES)  # 𝑧 is 32 random bytes

        if d is None or z is None:
            raise ValueError("Random bit generation failed.")

        ek, dk = self.keygen_internal(d, z)
        return ek, dk

    def keygen_internal(self, d: bytes, z: bytes) -> tuple[bytes, bytes]:
        """
        Algorithm 16: Uses randomness to generate an encapsulation key and a corresponding decapsulation key.

        Args:
            d (bytes): 32-byte seed for K-PKE key generation.
            z (bytes): 32-byte secret seed for implicit rejection.

        Returns:
            tuple[bytes, bytes]: (ek, dk) where dk = dk_pke || ek || H(ek) || z.
        """
        ek, dk_pke = self.pke.keygen(d)
        # embed ek, H(ek), and z into dk so it can be used in decaps for re-encryption and implicit rejection
        dk = dk_pke + ek + H(ek) + z
        return ek, dk

    def encaps(self, ek: bytes) -> tuple[bytes, bytes]:
        """
        Algorithm 20: Uses the encapsulation key to generate a shared secret key and an associated ciphertext.

        Args:
            ek (bytes): Encapsulation key of length 384 * k + 32.

        Returns:
            tuple[bytes, bytes]: (K, c) where K is a 32-byte shared secret and c is the ciphertext of length 32(du * k + dv).

        Raises:
            ValueError: If ek fails Section 7.2 validation or if random bit generation fails.
        """
        if not self.check_ek(ek):
            raise ValueError("Encapsulation key check failed.")

        m = secrets.token_bytes(SEED_BYTES)

        if m is None:
            raise ValueError("Random bit generation failed.")

        shared_key, c = self.encaps_internal(ek, m)
        return shared_key, c

    def encaps_internal(self, ek: bytes, m: bytes) -> tuple[bytes, bytes]:
        """
        Algorithm 17: Uses the encapsulation key and randomness to generate a key and an associated ciphertext.

        Args:
            ek (bytes): Validated encapsulation key.
            m (bytes): 32-byte random message.

        Returns:
            tuple[bytes, bytes]: (K, c) where K is 32 bytes and c is the K-PKE ciphertext.
        """
        # bind shared key K and randomness r to m and H(ek) (FO transform)
        shared_key, r = G(m + H(ek))

        c = self.pke.encrypt(ek, m, r)
        return shared_key, c

    def decaps(self, dk: bytes, c: bytes) -> bytes:
        """
        Algorithm 21: Uses the decapsulation key to produce a shared secret key from a ciphertext.

        Args:
            dk (bytes): Decapsulation key of length 768 * k + 96.
            c (bytes): Ciphertext of length 32(du * k + dv).

        Returns:
            bytes: 32-byte shared secret key or implicit rejection key if c is invalid.

        Raises:
            ValueError: If dk or c fails Section 7.3 validation.
        """
        # 7.3 input check
        if not self.check_dk_and_c(dk, c):
            raise ValueError("Decapsulation key or ciphertext check failed")

        K_prime = self.decaps_internal(dk, c)
        return K_prime

    def decaps_internal(self, dk: bytes, c: bytes) -> bytes:
        """
        Algorithm 18: Uses the decapsulation key to produce a shared secret key from a ciphertext.

        Args:
            dk (bytes): Validated decapsulation key (dk_pke || ek || H(ek) || z).
            c (bytes): Validated ciphertext.

        Returns:
            bytes: 32-byte shared secret key K' if re-encryption matches c, otherwise a fallback key K_bar = J(z || c).
        """
        # unpack dk = dk_pke (384k) || ek (384k + 32) || H(ek) (32) || z (32)
        k = self.params.k
        dk_pke = dk[: 384 * k]
        ek_pke = dk[384 * k : 768 * k + 32]
        h = dk[768 * k + 32 : 768 * k + 64]
        z = dk[768 * k + 64 : 768 * k + 96]

        m_prime = self.pke.decrypt(dk_pke, c)
        shared_key_prime, r_prime = G(m_prime + h)
        # precompute fallback key for implicit rejection
        shared_key_bar = J(z + c)

        # re-encrypt to detect modified ciphertext, and when detected, return the fallback key for implicit rejection
        c_prime = self.pke.encrypt(ek_pke, m_prime, r_prime)
        if c != c_prime:
            shared_key_prime = shared_key_bar
        return shared_key_prime

    def check_ek(self, ek: bytes) -> bool:
        """
        Section 7.2: Type and modulus check for encapsulation key (ek).

        Args:
            ek (bytes): Encapsulation key.

        Returns:
            bool: True if ek has length 384 * k + 32 and all encoded 12-bit coefficients are < q.
        """
        # 7.2 (1) Type / length check
        k = self.params.k
        if len(ek) != 384 * k + 32:
            return False

        # 7.2 (2) Modulus check: ByteDecode(..., 12) reduces mod q
        t = ek[: 384 * k]
        return t == b"".join(
            ByteEncode(ByteDecode(t[384 * i : 384 * (i + 1)], 12), 12) for i in range(k)
        )

    def check_dk(self, dk: bytes) -> bool:
        """
        Section 7.3: Type and hash check for decapsulation key (dk).

        Args:
            dk (bytes): Decapsulation key.

        Returns:
            bool: True if dk has length 768 * k + 96 and H(ek) matches the hash of the embedded ek.
        """
        # 7.3 (2) Type / length check
        k = self.params.k
        if len(dk) != 768 * k + 96:
            return False

        # 7.3 (3) Hash check: verify stored H(ek) matches recomputed H(ek)
        return H(dk[384 * k : 768 * k + 32]) == dk[768 * k + 32 : 768 * k + 64]

    def check_dk_and_c(self, dk: bytes, c: bytes) -> bool:
        """
        Section 7.3: Type and hash check for decapsulation key (dk) and ciphertext (c).

        Args:
            dk (bytes): Decapsulation key.
            c (bytes): Ciphertext.

        Returns:
            bool: True if c has length 32(du * k + dv) and dk passes check_dk.
        """
        # 7.3 (1) Ciphertext length check, followed by 7.3 (2) and (3) dk checks
        k = self.params.k
        du = self.params.du
        dv = self.params.dv
        return False if len(c) != 32 * (du * k + dv) else self.check_dk(dk)

    def check_keypair(
        self, ek: bytes, dk: bytes, d: bytes | None = None, z: bytes | None = None
    ) -> bool:
        """
        Section 7.1: Key pair check for encapsulation key (ek) and decapsulation key (dk).

        Args:
            ek (bytes): Encapsulation key.
            dk (bytes): Decapsulation key.
            d (bytes | None): Optional 32-byte keygen seed for regeneration check.
            z (bytes | None): Optional 32-byte implicit rejection seed for regeneration check.

        Returns:
            bool: True if the key pair passes all checks, including optional regeneration check if d and z are provided.
        """
        # 7.1 (1) Seed consistency: if both seeds are provided, regenerated keys must match the provided keys
        if d is not None and z is not None and self.keygen_internal(d, z) != (ek, dk):
            return False

        # 7.1 (2)-(3) Key format, modulus and hash checks
        if not self.check_ek(ek) or not self.check_dk(dk):
            return False

        # 7.1 (4) Pair-wise consistency: fresh encaps/decaps round-trip must yield the same key
        m = secrets.token_bytes(SEED_BYTES)
        K, c = self.encaps_internal(ek, m)
        K_prime = self.decaps_internal(dk, c)
        return K == K_prime  # ruff: ignore[yoda-conditions]
