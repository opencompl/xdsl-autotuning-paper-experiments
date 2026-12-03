"""Geometric-mean performance ratios for the square matmul sweep."""

from pathlib import Path
from statistics import geometric_mean

import numpy as np
import pandas as pd

from plotting.plot_data import SAMPLE_KEY, best_of_repeats

BASELINES = ("libxsmm", "libxtcmm", "mkl", "aocl")
CASE_KEY = ("dtype", "M", "N", "K")


def summarize_matmul(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each machine, both pooled across precisions and per precision.

    Each (dtype, M, N, K) case has equal weight after taking the fastest repeat.
    Both scores are 100 * geomean(reference_time / implementation_time).
    The baseline-only reference picks the fastest of BASELINES at each case;
    its score can exceed 100 when an implementation outperforms the baselines.
    """
    sample_key = ("machine", "dtype", *SAMPLE_KEY)
    required = (*sample_key, "time")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"missing matmul columns: {sorted(missing)}")
    if df.empty or df[list(required)].isna().to_numpy().any():
        raise ValueError("matmul measurements must be nonempty with no missing values")
    if not (
        df["dtype"].isin(("f32", "f64"))
        & df["M"].eq(df["N"])
        & df["M"].eq(df["K"])
        & np.isfinite(df["M"])
        & df["M"].gt(0)
        & df["M"].mod(1).eq(0)
    ).all():
        raise ValueError(
            "expected FP32/FP64 square matmuls with positive integer sizes"
        )
    if not (np.isfinite(df["time"]) & df["time"].gt(0)).all():
        raise ValueError("matmul timings must be finite and positive")

    rows = []
    measured = best_of_repeats(df, sample_key)
    for machine, machine_data in measured.groupby("machine", sort=True):
        times = machine_data.pivot(
            index=list(CASE_KEY), columns="variant", values="time"
        )
        missing_baselines = set(BASELINES) - set(times.columns)
        if missing_baselines:
            raise ValueError(
                f"{machine}: missing baselines {sorted(missing_baselines)}"
            )
        if times.isna().any().any():
            raise ValueError(
                f"{machine}: every implementation must cover the same precision/size cases"
            )

        for dtype in ("all", *sorted(machine_data["dtype"].unique())):
            group = times if dtype == "all" else times.xs(dtype, level="dtype")
            best = group.min(axis=1)
            best_baseline = group[list(BASELINES)].min(axis=1)
            for variant in group.columns:
                time = group[variant]
                rows.append(
                    {
                        "machine": machine,
                        "dtype": dtype,
                        "variant": variant,
                        "cases": len(group),
                        "best_observed_percent": 100 * geometric_mean(best / time),
                        "best_baseline_percent": 100
                        * geometric_mean(best_baseline / time),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+", help="Square matmul JSONL files")
    parser.add_argument(
        "--output", type=Path, help="Also write the summary as .jsonl or .csv"
    )
    args = parser.parse_args()
    if args.output is not None and args.output.suffix not in (".jsonl", ".csv"):
        parser.error("--output must have a .jsonl or .csv extension")

    try:
        df = pd.concat(
            [pd.read_json(path, lines=True) for path in args.input], ignore_index=True
        )
        summary = summarize_matmul(df)
    except ValueError as error:
        parser.error(str(error))

    print(
        "Scores: % of per-case best throughput, across all implementations or baselines."
    )
    print("Baselines: LIBXSMM, XTC, MKL, AOCL. Baseline-only scores may exceed 100%.")
    print(
        "Higher is better. dtype=all pools the supplied precisions, one vote per case."
    )
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    if args.output is not None:
        if args.output.suffix == ".jsonl":
            summary.to_json(
                args.output, orient="records", lines=True, double_precision=15
            )
        else:
            summary.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
