"""Geometric-mean performance ratios for the square matmul sweep."""

from pathlib import Path
from statistics import geometric_mean
from typing import cast

import pandas as pd

from plotting.plot_data import SAMPLE_KEY, best_of_repeats

BASELINES = ("libxsmm", "libxtcmm", "mkl", "aocl")


def summarize_matmul(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each machine and datatype using each case's fastest repeat."""
    rows = []
    measured = best_of_repeats(df, ("machine", "dtype", *SAMPLE_KEY))
    for key, machine_data in measured.groupby(["machine", "dtype"], sort=True):
        machine, dtype = cast(tuple[str, str], key)
        times = machine_data.pivot(
            index=["M", "N", "K"], columns="variant", values="time"
        )
        best = times.min(axis=1)
        best_baseline = times[list(BASELINES)].min(axis=1)
        for variant in times.columns:
            rows.append(
                {
                    "machine": machine,
                    "dtype": dtype,
                    "best_observed_percent": 100
                    * geometric_mean(best / times[variant]),
                    "best_baseline_percent": 100
                    * geometric_mean(best_baseline / times[variant]),
                    "variant": variant,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+", help="Square matmul JSONL files")
    parser.add_argument("--output", type=Path, required=True, help="Summary JSONL file")
    args = parser.parse_args()

    df = pd.concat(
        [pd.read_json(path, lines=True) for path in args.input], ignore_index=True
    )
    summarize_matmul(df).to_json(
        args.output, orient="records", lines=True, double_precision=2
    )


if __name__ == "__main__":
    main()
