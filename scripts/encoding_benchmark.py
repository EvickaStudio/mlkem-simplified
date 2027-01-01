# Coauthored by: Claude Opus 5.5
"""Compare ciphertext compression and encoding of ML-KEM-768 and SML-KEM-768.

Each round uses the same inputs for both variants and times the single steps as
well as the full internal Encaps/Decaps calls, so both can be compared.
"""

import argparse
import csv
import gc
import platform
import random
import statistics
from itertools import starmap
from pathlib import Path
from time import perf_counter_ns

from mlkem_simplified.encoding import ByteDecode, ByteEncode
from mlkem_simplified.k_pke import KPKE
from mlkem_simplified.ml_kem import MLKEM
from mlkem_simplified.params import ML_KEM_768, SML_KEM_768, ParameterSet, n, q

from . import profiling as prof

VARIANTS = {"ML-KEM-768": ML_KEM_768, "SML-KEM-768": SML_KEM_768}
COLUMNS = ("Compress", "ByteEncode", "ByteDecode", "Decompress", "Encaps", "Decaps")


def time_steps(params: ParameterSet, polys: list[list[int]]) -> list[int]:
    """Time the steps for one ciphertext (u, v), with the same helpers as K-PKE."""
    bits = [params.du] * params.k + [params.dv]
    t0 = perf_counter_ns()
    compressed = list(starmap(KPKE._compress, zip(polys, bits, strict=True)))
    t1 = perf_counter_ns()
    encoded = list(starmap(ByteEncode, zip(compressed, bits, strict=True)))
    t2 = perf_counter_ns()
    decoded = list(starmap(ByteDecode, zip(encoded, bits, strict=True)))
    t3 = perf_counter_ns()
    for f, d in zip(decoded, bits, strict=True):
        KPKE._decompress(f, d)
    t4 = perf_counter_ns()
    if decoded != compressed:
        raise RuntimeError(f"Encoding round-trip mismatch for {params}")
    return [t1 - t0, t2 - t1, t3 - t2, t4 - t3]


def collect(runs: int, warmup: int, seed: int) -> dict[str, list[list[int]]]:
    """Paired rounds in random variant order, without garbage collection."""
    kems = {name: MLKEM(params) for name, params in VARIANTS.items()}
    rows = {name: [] for name in VARIANTS}
    order, rng = list(VARIANTS), random.Random(seed)
    enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(-warmup, runs):
            # u and v look like uniformly random elements of Z_q
            polys = [[rng.randrange(q) for _ in range(n)] for _ in range(4)]
            seeds = prof.inputs(i, seed)
            rng.shuffle(order)
            for name in order:
                steps = time_steps(VARIANTS[name], polys)
                _, encaps, decaps = prof.exchange(kems[name], seeds, None)
                if i >= 0:
                    rows[name].append([*steps, encaps, decaps])
    finally:
        if enabled:
            gc.enable()
    return rows


def print_change(label: str, encaps: list[float], decaps: list[float]) -> None:
    """Print the median and interquartile range of the paired differences."""
    cells = []
    for values in (encaps, decaps):
        low, med, high = statistics.quantiles(values, n=4)
        cells.append(f"{med:+.2f} [{low:+.2f}, {high:+.2f}]")
    print(f"{label:30} {cells[0]:24} {cells[1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=prof.OUTPUT_DIR)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=768)
    args = parser.parse_args()
    if args.runs < 2 or args.warmup < 0:
        parser.error("Use at least 2 runs and nonnegative warmup")

    print(f"Python {platform.python_version()}, {platform.platform()}")
    print(f"{args.runs} rounds per variant ...", flush=True)
    rows = collect(args.runs, args.warmup, args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "benchmark_encoding.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("round", "variant", *[f"{c}_ns" for c in COLUMNS]))
        for name, group in rows.items():
            writer.writerows((i, name, *row) for i, row in enumerate(group))
    print(path)

    print("\nMedian in ms")
    for name, group in rows.items():
        medians = [statistics.median(c) / 1e6 for c in zip(*group, strict=True)]
        print(name, *(f"{c} {m:.2f}" for c, m in zip(COLUMNS, medians, strict=True)))

    # SML-KEM-768 minus ML-KEM-768 in the same round
    compress, encode, decode, decompress, encaps, decaps = (
        [(s - m) / 1e6 for m, s in zip(normal, simplified, strict=True)]
        for normal, simplified in zip(
            zip(*rows["ML-KEM-768"], strict=True),
            zip(*rows["SML-KEM-768"], strict=True),
            strict=True,
        )
    )
    compression = [a + b for a, b in zip(compress, decompress, strict=True)]
    encoding = [a + b for a, b in zip(encode, decode, strict=True)]
    print("\nPaired median change in ms [IQR], SML-KEM-768 minus ML-KEM-768")
    print(f"{'':30} {'Encaps':24} Decaps")
    print_change("Compression / decompression", compress, compression)
    print_change("Encoding / decoding", encode, encoding)
    print_change(
        "Total of these steps",
        [a + b for a, b in zip(compress, encode, strict=True)],
        [a + b for a, b in zip(compression, encoding, strict=True)],
    )
    print_change("Full call (for comparison)", encaps, decaps)


if __name__ == "__main__":
    main()
