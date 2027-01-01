# Coauthored by: Claude Opus 5.5
"""Generate thesis figures. Use --benchmark --profile --reuse to redraw saved data."""

import os

import matplotlib.pyplot as plt
import numpy as np

from mlkem_simplified.encoding import ByteDecode, Decompress
from mlkem_simplified.k_pke import KPKE
from mlkem_simplified.params import (
    ML_KEM_512,
    ML_KEM_768,
    ML_KEM_1024,
    SML_KEM_768,
    ParameterSet,
    n,
    q,
)
from mlkem_simplified.poly import poly_add, poly_sub

from . import profiling as prof

OUTPUT_DIR = prof.OUTPUT_DIR
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical order
GRAY = "#9a9a9a"
OBJECTS = ["Encapsulation key", "Decapsulation key", "Ciphertext"]
NOISE_TRIALS = 500  # key pairs, each gives n = 256 noise coefficients
FAILURE_TRIALS = 400  # key pairs per (du, dv), each decrypts 256 message bits
# entry functions per category, chosen so that no category calls another one
PROFILE_CATEGORIES = {
    "Multiplication (NTT / schoolbook)": {"NTT", "INTT", "MultiplyNTTs", "poly_mul"},
    "Sampling incl. XOF": {"SampleNTT", "SamplePolyCBD"},
    "Hashing (G, H, J, PRF)": {"G", "H", "J", "PRF"},
    "Byte encoding / decoding": {"ByteEncode", "ByteDecode"},
    "Compression incl. message": {"Compress", "Decompress"},
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#dddddd",
        "axes.axisbelow": True,
    }
)


def sizes(params: ParameterSet) -> list[int]:
    """Byte sizes (ek, dk, c) after FIPS 203, Section 8."""
    k, du, dv = params.k, params.du, params.dv
    return [384 * k + 32, 768 * k + 96, 32 * (du * k + dv)]


def save(fig: plt.Figure, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / filename, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {filename}")


def grouped_bars(
    groups: list[str],
    series: dict[str, list[float]],
    filename: str,
    ylabel: str = "Size in bytes",
    value_format: str = "%g",
    errors: dict[str, np.ndarray] | None = None,
) -> None:
    x = np.arange(len(groups))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for i, (label, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            values,
            width * 0.95,
            label=label,
            color=COLORS[i],
            yerr=errors[label] if errors else None,
            capsize=2,
            ecolor="#444444",
        )
        ax.bar_label(bars, fmt=value_format, padding=2, fontsize=8)
    ax.set_xticks(x, groups)
    ax.margins(y=0.15)
    ax.set_ylabel(ylabel)
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=len(series)
    )
    fig.tight_layout()
    save(fig, filename)


def benchmark_plot(args) -> None:
    data = prof.timings_ms(prof.measurements(args, False))
    medians, errors = {}, {}
    for name, times in data.items():
        low, med, high = np.percentile(times, [25, 50, 75], axis=0)
        medians[name] = med.tolist()
        errors[name] = np.array([med - low, high - med])
        print(name, "median ms (KeyGen, Encaps, Decaps)", med.round(3))
    speedups = np.divide(medians["SML-KEM-768-NO-NTT"], medians["SML-KEM-768"])
    print("Schoolbook / NTT ratios", speedups.round(2))
    suffix = "_internal" if args.internal else ""
    grouped_bars(
        list(prof.OPERATIONS),
        medians,
        f"benchmark_768_variants{suffix}.pdf",
        ylabel="Median runtime in ms (IQR whiskers)"
        if not args.internal
        else "Internal median (ms, IQR whiskers)",
        value_format="%.1f",
        errors=errors,
    )
    if args.internal:
        delta = np.subtract(data["SML-KEM-768"], data["ML-KEM-768"])
        print(
            "Paired median change in ms (12/12 minus 10/4)",
            np.median(delta, axis=0).round(3),
        )


def profile_shares(rows: list[dict], variant: str, op: str) -> list[float]:
    """Only add cumulative shares for disjoint entry points in this call graph."""
    group = [r for r in rows if r["variant"] == variant and r["op"] == op]
    if not group:
        raise ValueError(f"Missing profile for {variant}, {op}")
    shares = [
        sum(float(r["cum_pct"]) for r in group if r["function"] in names)
        for names in PROFILE_CATEGORIES.values()
    ]
    other = 100.0 - sum(shares)
    if other < -1e-6:
        raise ValueError("Check profile categories for overlapping calls")
    return [*shares, max(0.0, other)]


def profile_plot(args) -> None:
    rows = prof.measurements(args, True)
    categories = [*PROFILE_CATEGORIES, "Other"]
    x = np.arange(len(prof.VARIANTS_768))
    fig, axes = plt.subplots(1, len(prof.OPERATIONS), figsize=(6.5, 4), sharey=True)
    for ax, op in zip(axes, prof.OPERATIONS, strict=True):
        shares = np.array([profile_shares(rows, v, op) for v in prof.VARIANTS_768])
        bottoms = np.zeros(len(x))
        for category, values, color in zip(
            categories, shares.T, [*COLORS, "#7656a7", GRAY], strict=True
        ):
            ax.bar(x, values, 0.7, bottom=bottoms, color=color, label=category)
            bottoms += values
        ax.set_xticks(
            x,
            ["ML-KEM\n-768", "SML-KEM\n-768", "SML-KEM\n-768\n-NO-NTT"],
            fontsize=7,
        )
        ax.set_ylim(0, 100)
        ax.set_title(op + (" (internal)" if args.internal else ""), fontsize=10)
    axes[0].set_ylabel("Share of cProfile time (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    suffix = "_internal" if args.internal else ""
    save(fig, f"profile_768_variants{suffix}.pdf")


def decryption_noise(params: ParameterSet) -> np.ndarray:
    """Coefficients of w − μ in [−q/2, q/2): the noise that Decrypt rounds away."""
    kpke = KPKE(params)
    k, du, dv = params.k, params.du, params.dv
    noise = []
    for _ in range(NOISE_TRIALS):
        ek, dk = kpke.keygen(os.urandom(32))
        m = os.urandom(32)
        c = kpke.encrypt(ek, m, os.urandom(32))
        # same steps as KPKE.decrypt, but keep w instead of rounding it to m
        u = [
            kpke._decompress(ByteDecode(c[32 * du * i : 32 * du * (i + 1)], du), du)
            for i in range(k)
        ]
        v = kpke._decompress(ByteDecode(c[32 * du * k :], dv), dv)
        s_hat = [ByteDecode(dk[384 * i : 384 * (i + 1)], 12) for i in range(k)]
        acc = [0] * n
        for i in range(k):
            acc = poly_add(acc, kpke._multiply(s_hat[i], kpke._ntt(u[i])))
        w = poly_sub(v, kpke._intt(acc))
        mu = [Decompress(bit, 1) for bit in ByteDecode(m, 1)]
        noise.extend(poly_sub(w, mu))
    centered = np.array(noise)
    return np.where(centered > q // 2, centered - q, centered)


def noise_plot() -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.arange(-900, 901, 10)
    for color, (name, params) in zip(
        COLORS,
        [("ML-KEM-768", ML_KEM_768), ("SML-KEM-768", SML_KEM_768)],
        strict=False,
    ):
        print(f"sampling noise {name} ({NOISE_TRIALS} key pairs) ...")
        noise = decryption_noise(params)
        print(f"  std {noise.std():.1f}, max |noise| {np.abs(noise).max()}")
        ax.hist(
            noise,
            bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=color,
            label=f"{name} ($\\sigma$ = {noise.std():.0f})",
        )
    for boundary in (-q / 4, q / 4):
        ax.axvline(boundary, color="#444444", linestyle="--", linewidth=1)
    ax.text(
        q / 4,
        ax.get_ylim()[1] * 0.95,
        "decision boundary $\\pm q/4$ ",
        ha="right",
        va="top",
        fontsize=8,
    )
    ax.set_xlabel("Noise coefficient of $w - \\mu$")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.07, 1), fontsize=8)
    fig.tight_layout()
    save(fig, "noise_768_vs_simplified.pdf")


def bit_error_rate(params: ParameterSet) -> float:
    """Fraction of wrong bits, distinct from a full decapsulation failure rate."""
    kpke = KPKE(params)
    wrong_bits = 0
    for _ in range(FAILURE_TRIALS):
        ek, dk = kpke.keygen(os.urandom(32))
        m = os.urandom(32)
        decrypted = kpke.decrypt(dk, kpke.encrypt(ek, m, os.urandom(32)))
        wrong_bits += sum(
            (a ^ b).bit_count() for a, b in zip(m, decrypted, strict=True)
        )
    return wrong_bits / (FAILURE_TRIALS * 8 * len(m))


def failure_plot() -> None:
    sweeps = {  # label -> parameter sets with one of du/dv lowered from (10, 4)
        "$d_u$ = 4 … 12 ($d_v$ = 4)": [(du, 4) for du in range(4, 13)],
        "$d_v$ = 1 … 6 ($d_u$ = 10)": [(10, dv) for dv in range(1, 7)],
    }
    results = {}
    detection_limit = 1 / (FAILURE_TRIALS * n)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for color, (label, settings) in zip(COLORS, sweeps.items(), strict=False):
        rates, ciphertext_sizes = [], []
        for du, dv in settings:
            params = ParameterSet(k=3, eta1=2, eta2=2, du=du, dv=dv)
            if (du, dv) not in results:
                results[du, dv] = bit_error_rate(params)
            rates.append(results[du, dv])
            ciphertext_sizes.append(sizes(params)[2])
            print(f"  du={du:2} dv={dv:2} c={sizes(params)[2]} B  BER={rates[-1]:.2e}")
        rates = np.array(rates)
        observed = rates > 0
        shown = np.where(observed, rates, detection_limit)
        ax.plot(ciphertext_sizes, shown, color=color, linewidth=2, label=label)
        ax.scatter(
            np.array(ciphertext_sizes)[observed],
            rates[observed],
            s=30,
            color=color,
            zorder=3,
        )
        ax.scatter(
            np.array(ciphertext_sizes)[~observed],
            shown[~observed],
            s=30,
            facecolors="white",
            edgecolors=color,
            linewidths=1.5,
            zorder=3,
        )
    ax.axhline(detection_limit, color=GRAY, linestyle=":", linewidth=1)
    ax.plot(
        [], [], "o", mfc="white", mec="#444444", label="Zero errors (plotted at 1/N)"
    )
    ax.annotate(
        "ML-KEM-768\n(10, 4)",
        (sizes(ML_KEM_768)[2], detection_limit),
        xytext=(0, 18),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": "#444444", "linewidth": 0.8},
    )
    ax.set_yscale("log")
    ax.set_xlabel("Ciphertext size in bytes")
    ax.set_ylabel("Bit error rate")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "failure_rate_compression.pdf")


def main() -> None:
    # ML-KEM-768 vs. simplified version, grouped by transmitted/stored object
    grouped_bars(
        OBJECTS,
        {"ML-KEM-768": sizes(ML_KEM_768), "SML-KEM-768": sizes(SML_KEM_768)},
        "sizes_768_vs_simplified.pdf",
    )

    # All parameter sets, grouped by parameter set
    parameter_sets = {
        "ML-KEM-512": ML_KEM_512,
        "ML-KEM-768": ML_KEM_768,
        "ML-KEM-1024": ML_KEM_1024,
        "SML-KEM-768": SML_KEM_768,
    }
    all_sizes = [sizes(p) for p in parameter_sets.values()]
    grouped_bars(
        list(parameter_sets),
        {obj: [s[i] for s in all_sizes] for i, obj in enumerate(OBJECTS)},
        "sizes_all_parameter_sets.pdf",
    )


if __name__ == "__main__":
    # Sanity check against FIPS 203, Table 3
    assert sizes(ML_KEM_512) == [800, 1632, 768]
    assert sizes(ML_KEM_768) == [1184, 2400, 1088]
    assert sizes(ML_KEM_1024) == [1568, 3168, 1568]
    args = prof.options(graphs=True)
    OUTPUT_DIR = args.out
    NOISE_TRIALS = args.noise_trials
    FAILURE_TRIALS = args.failure_trials
    main()
    if args.benchmark:
        benchmark_plot(args)
    if args.profile:
        profile_plot(args)
    if args.noise:
        noise_plot()
    if args.failure:
        failure_plot()
