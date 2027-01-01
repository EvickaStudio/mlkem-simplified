# Coauthored by: Claude Opus 5.5
"""Measure public ML-KEM calls or paired internal calls, separately from cProfile."""

import argparse
import cProfile
import csv
import gc
import hashlib
import json
import platform
import pstats
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import Crypto

from mlkem_simplified import ml_kem
from mlkem_simplified.ml_kem import MLKEM
from mlkem_simplified.params import ML_KEM_768, SML_KEM_768, SML_KEM_768_NO_NTT

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output" / "new"
OPERATIONS = ("KeyGen", "Encaps", "Decaps")
VARIANTS_768 = {
    "ML-KEM-768": ML_KEM_768,
    "SML-KEM-768": SML_KEM_768,
    "SML-KEM-768-NO-NTT": SML_KEM_768_NO_NTT,
}
PACKAGE = Path(ml_kem.__file__).resolve().parent


def options(graphs: bool = False) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--benchmark", action="store_true", help="Time unprofiled calls"
    )
    parser.add_argument("--profile", action="store_true", help="Collect cProfile data")
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--profile-runs", type=int, default=50)
    parser.add_argument(
        "--seed", type=int, default=768, help="Order and internal inputs"
    )
    parser.add_argument(
        "--internal",
        action="store_true",
        help="Match d, z, m by round. Exclude public checks and RNG.",
    )
    if graphs:
        parser.add_argument(
            "--reuse",
            action="store_true",
            help="Read benchmark/profile CSVs instead of measuring",
        )
        parser.add_argument("--noise", action="store_true")
        parser.add_argument("--failure", action="store_true")
        parser.add_argument("--noise-trials", type=int, default=500)
        parser.add_argument("--failure-trials", type=int, default=400)
    args = parser.parse_args()
    if not graphs and not args.benchmark:
        args.profile = True
    if args.warmup < 0 or min(args.runs, args.profile_runs) < 1:
        parser.error("Use positive run counts and nonnegative warmup")
    if graphs and min(args.noise_trials, args.failure_trials) < 1:
        parser.error("Use positive trial counts")
    if graphs and args.reuse and not (args.benchmark or args.profile):
        parser.error("--reuse needs --benchmark or --profile")
    return args


def inputs(index: int, seed: int) -> tuple[bytes, bytes, bytes]:
    """Public deterministic test inputs. Never use these for actual keys."""
    data = hashlib.shake_256(f"mlkem/{seed}/{index}".encode()).digest(96)
    return data[:32], data[32:64], data[64:]


def exchange(kem: MLKEM, seeds: tuple | None, profiles: tuple | None) -> list[int]:
    """Time each call or profile it. Keep input setup and checks outside."""
    times = []

    def call(i, func, *args):
        if profiles is not None:
            return profiles[i].runcall(func, *args)
        start = perf_counter_ns()
        value = func(*args)
        elapsed = perf_counter_ns() - start
        times.append(elapsed)
        return value

    if seeds is None:
        ek, dk = call(0, kem.keygen)
        key, c = call(1, kem.encaps, ek)
        output = call(2, kem.decaps, dk, c)
    else:
        d, z, m = seeds
        ek, dk = call(0, kem.keygen_internal, d, z)
        key, c = call(1, kem.encaps_internal, ek, m)
        output = call(2, kem.decaps_internal, dk, c)
    p = kem.params
    if key != output or len(c) != 32 * (p.du * p.k + p.dv):
        raise RuntimeError(f"Round-trip or length mismatch for {p}")
    return times


def collect(args: argparse.Namespace, profile: bool) -> list:
    """A fresh exchange for each variant per round. Exclude warmup rows."""
    kems = {name: MLKEM(params) for name, params in VARIANTS_768.items()}
    profilers = (
        {name: tuple(cProfile.Profile() for _ in OPERATIONS) for name in kems}
        if profile
        else {}
    )
    rounds = args.profile_runs if profile else args.runs
    order, rng, rows = list(kems), random.Random(args.seed), []
    enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(-args.warmup, rounds):
            rng.shuffle(order)
            seeds = inputs(i, args.seed) if args.internal else None
            for pos, name in enumerate(order):
                pr = profilers.get(name) if i >= 0 else None
                times = exchange(kems[name], seeds, pr)
                if i >= 0 and not profile:
                    rows.append((i, pos, name, *times))
    finally:
        if enabled:
            gc.enable()
    return profile_rows(profilers, rounds) if profile else rows


def profile_rows(profilers: dict, rounds: int) -> list:
    rows = []
    for name, group in profilers.items():
        for op, pr in zip(OPERATIONS, group, strict=True):
            stats = pstats.Stats(pr)
            for (file, line, fn), (_, nc, tt, ct, _) in stats.stats.items():
                path = Path(file)
                if path.resolve().parent == PACKAGE:
                    rows.append(
                        (
                            name,
                            op,
                            path.name,
                            line,
                            fn,
                            nc / rounds,
                            100 * tt / stats.total_tt,
                            100 * ct / stats.total_tt,
                        )
                    )
    return rows


def measurements(args: argparse.Namespace, profile: bool) -> list[dict]:
    mode = "internal" if args.internal else "public"
    kind = "profile" if profile else "benchmark"
    path = args.out / f"{kind}_{mode}.csv"
    if not getattr(args, "reuse", False):
        count = args.profile_runs if profile else args.runs
        print(f"{kind} ({mode}), {count} rounds per variant ...", flush=True)
        rows = collect(args, profile)
        args.out.mkdir(parents=True, exist_ok=True)
        header = (
            (
                "variant",
                "op",
                "file",
                "line",
                "function",
                "calls_per_op",
                "self_pct",
                "cum_pct",
            )
            if profile
            else ("round", "position", "variant", *[f"{op}_ns" for op in OPERATIONS])
        )
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
        meta = {
            "mode": mode,
            "kind": kind,
            "rounds": count,
            "seed": args.seed,
            "warmup": args.warmup,
            "python": sys.version,
            "optimize": sys.flags.optimize,
            "platform": platform.platform(),
            "pycryptodome": Crypto.__version__,
            "gc_enabled": False,
            "timer": "cProfile" if profile else "perf_counter_ns",
        }
        path.with_suffix(".json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
    print(path)
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def timings_ms(rows: list[dict]) -> dict:
    """Group by round, rejecting duplicate or missing observations."""
    groups = {name: {} for name in VARIANTS_768}
    for row in rows:
        group = groups[row["variant"]]
        index = int(row["round"])
        if index in group:
            raise ValueError(f"Duplicate row for {row['variant']} in round {index}")
        group[index] = [int(row[f"{op}_ns"]) / 1e6 for op in OPERATIONS]
    ref = next(iter(groups.values()))
    if not ref or any(g.keys() != ref.keys() for g in groups.values()):
        raise ValueError("Incomplete benchmark CSV")
    return {name: [g[i] for i in sorted(ref)] for name, g in groups.items()}


def print_profiles(rows: list[dict]) -> None:
    print("cProfile shares. Cumulative percentages include children and overlap.")
    for name in VARIANTS_768:
        for op in OPERATIONS:
            group = [r for r in rows if r["variant"] == name and r["op"] == op]
            for field in ("self_pct", "cum_pct"):
                print(f"\n{name} / {op} / {field}")
                print(f"{'function':24} {'location':22} {'calls/op':>10} {'share':>8}")
                for r in sorted(group, key=lambda x: -float(x[field]))[:15]:
                    loc = f"{r['file']}:{r['line']}"
                    print(
                        f"{r['function']:24} {loc:22} {float(r['calls_per_op']):10.2f}"
                        f" {float(r[field]):7.2f}%"
                    )


if __name__ == "__main__":
    args = options()
    if args.benchmark:
        print("Unprofiled medians (ms)", *OPERATIONS)
        for name, times in timings_ms(measurements(args, False)).items():
            print(
                name, *(f"{statistics.median(c):.3f}" for c in zip(*times, strict=True))
            )
    if args.profile:
        print_profiles(measurements(args, True))
