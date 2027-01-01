# K-PKE (underlying public-key encryption scheme for ML-KEM)
# Reference: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf
from .encoding import ByteDecode, ByteEncode, Compress, Decompress
from .hashing import PRF, G
from .ntt import INTT, NTT, MultiplyNTTs
from .params import SML_KEM_768, ParameterSet, n
from .poly import poly_add, poly_mul, poly_sub
from .sample import SampleNTT, SamplePolyCBD


class KPKE:
    """
    K-PKE scheme used internally by ML-KEM.
    """

    def __init__(self, params: ParameterSet = SML_KEM_768) -> None:
        """
        Initializes K-PKE for a given parameter set.

        Args:
            params (ParameterSet): ML-KEM parameter set, default is SML_KEM_768.
        """
        self.params = params

    def keygen(self, d: bytes) -> tuple[bytes, bytes]:
        """
        Algorithm 13: Uses randomness to generate an encryption key and a corresponding decryption key.

        Args:
            d (bytes): 32-byte seed.

        Returns:
            tuple[bytes, bytes]: (ek_pke, dk_pke) where len(ek_pke) = 384 * k + 32 and len(dk_pke) = 384 * k.
        """
        k, eta1 = self.params.k, self.params.eta1

        # appending k provides domain separation between parameter sets
        rho, sigma = G(d + bytes([k]))

        # PRF counter N (different from n = 256)
        N = 0

        # generate public matrix A_hat in (ℤ_𝑞 ^256)^𝑘×𝑘
        A_hat = []
        for i in range(k):
            row = []
            for j in range(k):
                # 𝐀_hat[𝑖, 𝑗] ← SampleNTT(𝜌‖𝑗‖𝑖)
                poly = SampleNTT(rho + bytes([j, i]))
                row.append(poly)
            A_hat.append(row)

        # secret vector s and error vector e sampled from CBD_eta1(PRF(eta1, sigma, N))
        s = []
        for _ in range(k):
            # 𝐬[𝑖] ∈ ℤ_𝑞 ^256 sampled from CBD
            s.append(SamplePolyCBD(PRF(eta1, sigma, N), eta1))
            N += 1

        e = []
        for _ in range(k):
            # 𝐞[𝑖] ∈ ℤ_𝑞 ^256 sampled from CBD
            e.append(SamplePolyCBD(PRF(eta1, sigma, N), eta1))
            N += 1

        # s_hat: run NTT 𝑘 times (once for each coordinate of 𝐬)
        s_hat = [self._ntt(s_i) for s_i in s]
        # e_hat: run NTT 𝑘 times
        e_hat = [self._ntt(e_i) for e_i in e]

        # Module-LWE public key in NTT domain: t_hat = A_hat * s_hat + e_hat
        t_hat = []
        for i in range(k):
            acc = [0] * n
            for j in range(k):
                acc = poly_add(acc, self._multiply(A_hat[i][j], s_hat[j]))
            t_hat.append(poly_add(acc, e_hat[i]))

        # store seed rho instead of full k x k matrix A_hat
        ek_pke = b"".join(ByteEncode(t_i, 12) for t_i in t_hat) + rho
        dk_pke = b"".join(ByteEncode(s_i, 12) for s_i in s_hat)
        return ek_pke, dk_pke

    def encrypt(self, ek_pke: bytes, m: bytes, r: bytes) -> bytes:
        """
        Algorithm 14: Uses the encryption key to encrypt a plaintext message using the randomness 𝑟.

        Args:
            ek_pke (bytes): K-PKE encryption key of length 384 * k + 32.
            m (bytes): 32-byte message (256 bits).
            r (bytes): 32-byte encryption randomness.

        Returns:
            bytes: Ciphertext c = c1 || c2 of length 32 * (du * k + dv).
        """
        k, eta1, eta2 = self.params.k, self.params.eta1, self.params.eta2
        du, dv = self.params.du, self.params.dv

        N = 0

        # unpack ek_pke = ByteEncode_12(t_hat) || rho
        t_hat = [ByteDecode(ek_pke[384 * i : 384 * (i + 1)], 12) for i in range(k)]
        rho = ek_pke[384 * k : 384 * k + 32]

        # regenerate A_hat from rho (matches Algorithm 13)
        A_hat = []
        for i in range(k):
            row = []
            for j in range(k):
                # 𝐀_hat[𝑖, 𝑗] ← SampleNTT(𝜌‖𝑗‖𝑖)
                poly = SampleNTT(rho + bytes([j, i]))
                row.append(poly)
            A_hat.append(row)

        # secret vector y, error vector e1 and error polynomial e2 sampled from CBD_eta1(PRF(eta1, r, N)) and CBD_eta2(PRF(eta2, r, N))
        y = []
        for _ in range(k):
            # 𝐲[𝑖] ∈ ℤ_𝑞 ^256 sampled from CBD
            y.append(SamplePolyCBD(PRF(eta1, r, N), eta1))
            N += 1

        e1 = []
        for _ in range(k):
            # 𝐞1[𝑖] ∈ ℤ_𝑞 ^256 sampled from CBD
            e1.append(SamplePolyCBD(PRF(eta2, r, N), eta2))
            N += 1

        e2 = SamplePolyCBD(PRF(eta2, r, N), eta2)

        y_hat = [self._ntt(y_i) for y_i in y]

        # u = INTT(A_hat^T * y_hat) + e1
        u = []
        for i in range(k):
            acc = [0] * n
            for j in range(k):
                acc = poly_add(acc, self._multiply(A_hat[j][i], y_hat[j]))
            u.append(poly_add(self._intt(acc), e1[i]))  # NTT^−1(...) + 𝐞1

        # scale message bits from {0, 1} to {0, q/2} to avoid small LWE noise flipping bits
        mu = [Decompress(b, 1) for b in ByteDecode(m, 1)]

        # v = INTT(t_hat^T * y_hat) + e2 + mu
        v = [0] * n
        for j in range(k):
            v = poly_add(v, self._multiply(t_hat[j], y_hat[j]))
        v = poly_add(poly_add(self._intt(v), e2), mu)

        # lossy compression to reduce ciphertext size (skipped if du/dv = 12, simplified, not in FIPS 203)
        c1 = b"".join(ByteEncode(self._compress(u_i, du), du) for u_i in u)
        c2 = ByteEncode(self._compress(v, dv), dv)

        return c1 + c2

    def decrypt(self, dk_pke: bytes, c: bytes) -> bytes:
        """
        Algorithm 15: Uses the decryption key to decrypt a ciphertext.

        Args:
            dk_pke (bytes): K-PKE decryption key of length 384 * k.
            c (bytes): Ciphertext of length 32 * (du * k + dv).

        Returns:
            bytes: message (m)
        """
        k, du, dv = self.params.k, self.params.du, self.params.dv

        c1 = c[: 32 * du * k]
        c2 = c[32 * du * k : 32 * (du * k + dv)]

        # decompress ciphertext polynomials u' and v' from c1 and c2 and unpack decryption key s_hat from dk_pke
        u_prime = [
            self._decompress(ByteDecode(c1[32 * du * i : 32 * du * (i + 1)], du), du)
            for i in range(k)
        ]
        v_prime = self._decompress(ByteDecode(c2, dv), dv)
        s_hat = [ByteDecode(dk_pke[384 * i : 384 * (i + 1)], 12) for i in range(k)]

        # w = v' − INTT(s_hat^T * NTT(u')) ~= mu + small_noise
        acc = [0] * n
        for i in range(k):
            acc = poly_add(acc, self._multiply(s_hat[i], self._ntt(u_prime[i])))
        w = poly_sub(v_prime, self._intt(acc))

        # Compress_1 rounds values near 0 (or q) to bit 0 and values near q/2 to bit 1
        m = ByteEncode([Compress(x, 1) for x in w], 1)
        return m

    def _ntt(self, f: list[int]) -> list[int]:
        """
        Applies NTT if enabled in params, otherwise returns f unchanged (schoolbook mode).
        """
        return NTT(f) if self.params.use_ntt else f

    def _intt(self, f_hat: list[int]) -> list[int]:
        """
        Applies inverse NTT if enabled in params, otherwise returns f_hat unchanged.
        """
        return INTT(f_hat) if self.params.use_ntt else f_hat

    def _multiply(self, a: list[int], b: list[int]) -> list[int]:
        """
        Multiplies polynomials via MultiplyNTTs when `use_ntt` is True, else schoolbook multiplication poly_mul.
        """
        return MultiplyNTTs(a, b) if self.params.use_ntt else poly_mul(a, b)

    @staticmethod
    def _compress(f: list[int], d: int) -> list[int]:
        """
        Applies coefficient-wise Compress_d, and treats d = 12 as a no-op (simplified, not in FIPS 203).
        """
        return f if d == 12 else [Compress(x, d) for x in f]

    @staticmethod
    def _decompress(f: list[int], d: int) -> list[int]:
        """
        Applies coefficient-wise Decompress_d, and treats d = 12 as a no-op (simplified, not in FIPS 203).
        """
        return f if d == 12 else [Decompress(x, d) for x in f]
