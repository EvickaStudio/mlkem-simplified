# Official parameters for FIPS 203
# Reference: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf
from dataclasses import dataclass

# Note: some parameters are lowercased, as the highercased variants are already used for counter (N) and shared key (K)

# 2.3 Mathematical Symbols
n = 256  # Count of coefficients per polynomial
q = 3329  # Modulus, prime integer 3329 = 2⁸ * 13 + 1
ZETA = 17  # For NTT, is a primitive N-th root of unity modulo Q

SEED_BYTES = 32

# 8. Parameter Sets
k = 3  # Dimensions of matrix A_hat, s, e, y and e_1 for testing only!
# ETA1 = 2  # CBD parameter for s, e (KeyGen) and y (Encrypt)
# ETA2 = 2  # CBD parameter for e1, e2 (Encrypt)
# DU = 12  # For Compression, original 10
# DV = 12  # For Compression, original 4


@dataclass(frozen=True)
class ParameterSet:
    k: int  # Dimensions of matrix A_hat, s, e, y and e_1
    eta1: int  # CBD parameter for s, e (KeyGen) and y (Encrypt)
    eta2: int  # CBD parameter for e1, e2 (Encrypt)
    du: int  # For Compression, original 10
    dv: int  # For Compression, original 4
    use_ntt: bool = True  # False = schoolbook multiplication


# Original parameters for ML-KEM-512
ML_KEM_512 = ParameterSet(k=2, eta1=3, eta2=2, du=10, dv=4)
# Original parameters for ML-KEM-768
ML_KEM_768 = ParameterSet(k=3, eta1=2, eta2=2, du=10, dv=4)
# Original parameters for ML-KEM-1024
ML_KEM_1024 = ParameterSet(k=4, eta1=2, eta2=2, du=11, dv=5)
# Parameters for this simplified version of ML-KEM-768, no compression
SML_KEM_768 = ParameterSet(k=3, eta1=2, eta2=2, du=12, dv=12)
# Parameters for this simplified version of ML-KEM-768, no compression, no NTT
SML_KEM_768_NO_NTT = ParameterSet(k=3, eta1=2, eta2=2, du=12, dv=12, use_ntt=False)
