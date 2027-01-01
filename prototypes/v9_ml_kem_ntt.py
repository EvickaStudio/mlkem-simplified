# Full ML-KEM implementation with NTT, compared against schoolbook multiplication
from statistics import median
from time import perf_counter

from mlkem_simplified.encoding import ByteDecode
from mlkem_simplified.hashing import H
from mlkem_simplified.ml_kem import MLKEM
from mlkem_simplified.ntt import NTT, MultiplyNTTs
from mlkem_simplified.params import (
    ML_KEM_768,
    SML_KEM_768,
    SML_KEM_768_NO_NTT,
    ParameterSet,
    q,
)
from mlkem_simplified.poly import poly_mul

BENCHMARK_RUNS = 5


def show_vec(
    name: str, vec: list[list[int]], n: int = 8, centered: bool = False
) -> None:
    # Created by: Claude Opus 5.5
    for i, poly in enumerate(vec):
        # small values: show as [-eta, eta] instead of 3327, 3328
        shown = [c - q if c > q // 2 else c for c in poly] if centered else poly
        print(f"{name}[{i}]  {shown[:n]} ... {shown[-2:]}")


def parse_ek(ek: bytes, k: int) -> tuple[list[list[int]], bytes]:
    t = [ByteDecode(ek[384 * i : 384 * (i + 1)], 12) for i in range(k)]
    rho = ek[384 * k :]
    return t, rho


def demo(name: str, params: ParameterSet) -> None:
    # Coauthored by: Claude Opus 5.5
    k = params.k
    kem = MLKEM(params)
    ek, dk = kem.keygen()
    assert kem.check_keypair(ek, dk)
    shared_key, c = kem.encaps(ek)
    shared_key_2 = kem.decaps(dk, c)

    print(f"\n===== {name} =====")
    t, rho = parse_ek(ek, k)
    s = [ByteDecode(dk[384 * i : 384 * (i + 1)], 12) for i in range(k)]
    show_vec("t", t)
    show_vec("s", s, centered=True)

    print(f"\nPublic key (ek, {len(ek)} B):")
    print(f"t      {len(ek) - 32} B")
    print(f"rho    {rho.hex()}")

    print(f"\nPrivate key (dk, {len(dk)} B):")
    print(f"dk_pke {len(dk) - len(ek) - 64} B")
    print(f"ek     {len(ek)} B")
    print(f"H(ek)  {H(ek).hex()}")
    print(f"z      {dk[-32:].hex()}")

    print("\nEncaps")
    print(f"K      {shared_key.hex()}")
    print(f"c      {len(c)} B")

    print("\nDecaps")
    print(f"K'     {shared_key_2.hex()}")
    assert shared_key_2 == shared_key


def time_ms(func, *args) -> float:
    # Created by: Claude Opus 5.5
    # median wall-clock time of BENCHMARK_RUNS calls, in milliseconds
    times = []
    for _ in range(BENCHMARK_RUNS):
        start = perf_counter()
        func(*args)
        times.append((perf_counter() - start) * 1000)
    return median(times)


def benchmark_kem(params: ParameterSet) -> tuple[float, float, float]:
    # Created by: Claude Opus 5.5
    kem = MLKEM(params)
    ek, dk = kem.keygen()
    _, c = kem.encaps(ek)
    return time_ms(kem.keygen), time_ms(kem.encaps, ek), time_ms(kem.decaps, dk, c)


def benchmark() -> None:
    # Created by: Claude Opus 5.5
    print(f"\n===== Performance (median of {BENCHMARK_RUNS} runs) =====")

    # single polynomial multiplication: schoolbook O(n²) vs. NTT O(n log n)
    a, b = list(range(256)), list(range(256, 512))
    a_hat, b_hat = NTT(a), NTT(b)
    schoolbook = time_ms(poly_mul, a, b)
    ntt_mul_only = time_ms(MultiplyNTTs, a_hat, b_hat)
    ntt_transform = time_ms(NTT, a)
    print("\nOne polynomial multiplication:")
    print(f"  schoolbook poly_mul      {schoolbook:9.3f} ms")
    print(f"  NTT (one transform)      {ntt_transform:9.3f} ms")
    print(f"  MultiplyNTTs             {ntt_mul_only:9.3f} ms")
    print(f"  speedup (mul only)       {schoolbook / ntt_mul_only:9.1f}x")

    print(f"\n{'':22}{'KeyGen':>10}{'Encaps':>10}{'Decaps':>10}  (ms)")
    results = {}
    for name, params in [
        ("SML_KEM_768_NO_NTT", SML_KEM_768_NO_NTT),
        ("SML_KEM_768", SML_KEM_768),
        ("ML_KEM_768", ML_KEM_768),
    ]:
        results[name] = benchmark_kem(params)
        keygen, encaps, decaps = results[name]
        print(f"{name:22}{keygen:10.2f}{encaps:10.2f}{decaps:10.2f}")

    speedups = [
        no_ntt / ntt
        for no_ntt, ntt in zip(
            results["SML_KEM_768_NO_NTT"], results["SML_KEM_768"], strict=True
        )
    ]
    print(f"{'speedup NTT':22}" + "".join(f"{x:9.1f}x" for x in speedups))


if __name__ == "__main__":
    demo("SML_KEM_768_NO_NTT (schoolbook, no compression)", SML_KEM_768_NO_NTT)
    demo("SML_KEM_768 (NTT, no compression)", SML_KEM_768)
    demo("ML_KEM_768 (FIPS 203)", ML_KEM_768)
    benchmark()
