"""The initial FP32 exp sweep: cycles per element and speedup over LIBXSMM."""

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eval.datasets import EXP_DEGREES, EXP_LENGTHS
from plotting.plot_data import best_of_repeats
from plotting.plot_squares_baselines import (
    MARGIN_BOTTOM,
    MARGIN_LEFT,
    MARGIN_RIGHT,
    MARGIN_TOP,
    label_panel,
    microarchitecture,
)
from plotting.plot_style import (
    COLUMN_WIDTH,
    PAGE_WIDTH,
    column_figure,
    save,
    tidy_axes,
    use_paper_style,
    variant_style,
)

# The machines of the paper's schedule figure, one panel each, left to right.
# ``--schedules`` takes any number of datasets and draws only these.
SCHEDULE_MACHINES = ("rapper", "chartreuse7")


def exp_metrics(
    df: pd.DataFrame, *, degrees: tuple[int, ...] = EXP_DEGREES
) -> pd.DataFrame:
    """Keep the fastest of three sweeps at one fixed, matched code placement."""
    if df.empty or df["machine"].nunique() != 1:
        raise ValueError("exp needs measurements from exactly one machine")
    degree_column = df["degree"]
    assert isinstance(degree_column, pd.Series)
    if not (
        df["kernel"].eq("exp")
        & df["dtype"].eq("f32")
        & df["approximation"].eq(
            degree_column.map({3: "libxsmm-cubic", 5: "libxsmm-quintic"})
        )
    ).all():
        raise ValueError("exp needs FP32 with matching degree-3 or degree-5 metadata")
    if not (np.isfinite(df["time"]) & df["time"].gt(0)).all():
        raise ValueError("exp timings must be finite and positive")

    if "measurement" not in df or not all(df["measurement"].eq("paired-fixed-v2")):
        raise ValueError("exp needs paired-fixed-v2 measurements; rerun the dataset")
    key = ["variant", "degree", "elements"]
    if not all(df["placement_offset"].eq(0)):
        raise ValueError("exp needs one fixed placement at offset zero")
    for _, group in df.groupby(key):
        if set(group["repeat"]) != {1, 2, 3}:
            raise ValueError("exp needs exactly three sweeps")
    pairs = ["degree", "elements", "repeat"]
    grouped = df.groupby(pairs)
    if (
        df.duplicated([*pairs, "variant"]).any()
        or not all(grouped["variant"].nunique().eq(df["variant"].nunique()))
        or not all(grouped["code_address"].nunique().eq(1))
        or not all(df["order"].eq((df["repeat"] - 1) % 2))
    ):
        raise ValueError(
            "exp needs paired variants at the same address with alternating order"
        )

    measured = best_of_repeats(df, key)
    expected = {(degree, length) for degree in degrees for length in EXP_LENGTHS}
    for variant, group in measured.groupby("variant"):
        if set(zip(group["degree"], group["elements"], strict=True)) != expected:
            description = (
                "both degrees" if degrees == EXP_DEGREES else f"degrees {degrees}"
            )
            raise ValueError(f"{variant} needs all seven exp lengths for {description}")
    baseline = measured.query("variant == 'libxsmm'").set_index(["degree", "elements"])
    if baseline.empty:
        raise ValueError("exp needs a LIBXSMM baseline")
    baseline["baseline_time"] = baseline.pop("time")
    measured = measured.join(
        baseline[["baseline_time"]],
        on=["degree", "elements"],
    )
    measured["cycles_per_element"] = measured["time"] / measured["elements"]
    measured["speedup"] = measured.pop("baseline_time") / measured["time"]
    return measured.sort_values(["degree", "variant", "elements"])


# The schedule comparison is a paper figure one column wide: one panel per
# machine, side by side, sharing the y axis, the legend and the x label.  The
# y range starts well above zero to keep the figure short, with room under the
# curves for the legend and each machine's name.
SCHEDULE_YLIM = (0.6, 1.08)
SCHEDULE_YTICKS = (0.6, 0.7, 0.8, 0.9, 1.0)
# Every length gets a tick and a gridline, but only every other one a label:
# all seven do not fit across half a column.
SCHEDULE_XLABELS = (16, 64, 256, 1024)
# The gap between panels, wide enough that the end tick labels of neighbouring
# panels ("1024" and "16") stay apart.
SCHEDULE_GAP = 0.12
# Two panels with their margins and the gap between them fill the column; the
# margins are fixed in inches, so a single panel keeps the same axes.
SCHEDULE_AXES_WIDTH = (COLUMN_WIDTH - MARGIN_LEFT - MARGIN_RIGHT - SCHEDULE_GAP) / 2
SCHEDULE_AXES_HEIGHT = 1.11


def plot_exp(df: pd.DataFrame, *, output_path: Path | None = None) -> None:
    measured = exp_metrics(df)
    variants = ["libxsmm", *sorted(set(measured["variant"]) - {"libxsmm"})]
    fig, axes = column_figure(
        nrows=2,
        ncols=len(EXP_DEGREES),
        width=PAGE_WIDTH,
        aspect=0.5,
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for column, degree in enumerate(EXP_DEGREES):
        for variant in variants:
            group = measured[
                (measured["variant"] == variant) & (measured["degree"] == degree)
            ]
            style = variant_style(variant) | {"marker": "o"}
            if variant == "xdsl_libxsmm":
                # Keep the baseline visible when the literal port coincides.
                style |= {
                    "linestyle": "--",
                    "markerfacecolor": "none",
                    "markeredgewidth": 0.8,
                    "markersize": 4,
                }
            axes[0, column].plot(
                group["elements"], group["cycles_per_element"], **style
            )
            axes[1, column].plot(group["elements"], group["speedup"], **style)

        axes[0, column].set_title(f"Degree {degree}")
        axes[0, column].legend(loc="upper right")
        bottom = axes[-1, column]
        bottom.set_xlabel("FP32 elements")
        bottom.set_xscale("log", base=2)
        bottom.set_xticks(EXP_LENGTHS, [str(n) for n in EXP_LENGTHS])
        for ax in axes[:, column]:
            tidy_axes(ax)
    # Fix the lower limits only after both degrees have contributed to the
    # shared autoscale; doing it inside the loop clips the second column.
    for ax in axes[:, 0]:
        ax.set_ylim(bottom=0)
    # Nearly coincident curves still need room for their markers above 1x.
    axes[1, 0].set_ylim(top=cast(float, measured["speedup"].max()) * 1.05)
    axes[1, 0].set_ylabel("speedup vs LIBXSMM\n(same degree)")
    axes[0, 0].set_ylabel("cycles / element\n(minimum of three runs)")
    fig.tight_layout(pad=0.4)
    save(fig, output_path)


def plot_exp_schedules(
    dfs: Sequence[pd.DataFrame], *, output_path: Path | None = None
) -> None:
    """Quintic Horner and Estrin against LIBXSMM, one panel per machine."""
    variants = ["libxsmm", "compxsmm", "compxsmm_estrin"]
    panels: list[tuple[str, pd.DataFrame]] = []
    for df in dfs:
        measured = exp_metrics(df, degrees=(5,))
        if not set(variants) <= set(measured["variant"]):
            raise ValueError(
                "schedule comparison needs LIBXSMM, CompXSMM Horner and Estrin"
            )
        lower, upper = SCHEDULE_YLIM
        speedup = measured["speedup"]
        if not ((speedup > lower) & (speedup < upper)).all():
            raise ValueError(f"a speedup falls outside the fixed axis {SCHEDULE_YLIM}")
        panels.append((microarchitecture(df), measured))

    use_paper_style()
    count = len(panels)
    width = (
        MARGIN_LEFT
        + count * SCHEDULE_AXES_WIDTH
        + (count - 1) * SCHEDULE_GAP
        + MARGIN_RIGHT
    )
    height = SCHEDULE_AXES_HEIGHT + MARGIN_BOTTOM + MARGIN_TOP
    fig, axes = plt.subplots(
        1, count, figsize=(width, height), sharex=True, sharey=True, squeeze=False
    )
    fig.subplots_adjust(
        left=MARGIN_LEFT / width,
        right=1 - MARGIN_RIGHT / width,
        bottom=MARGIN_BOTTOM / height,
        top=1 - MARGIN_TOP / height,
        wspace=SCHEDULE_GAP / SCHEDULE_AXES_WIDTH,
    )
    for ax, (name, measured) in zip(axes[0], panels, strict=True):
        # The baseline is the reference every schedule is measured against.
        ax.axhline(1, color="black", linestyle="--", label="LIBXSMM")
        for variant, label, color in (
            ("compxsmm", "Horner", "#b2df8a"),
            ("compxsmm_estrin", "Estrin", "#a6cee3"),
        ):
            group = measured[measured["variant"] == variant]
            ax.plot(
                group["elements"],
                group["speedup"],
                label=label,
                color=color,
                marker="o",
                linestyle="-",
            )
        tidy_axes(ax)
        label_panel(ax, name)

    first = axes[0, 0]
    first.set_xscale("log", base=2)
    # A little room either side, so the end markers are not cut by the frame.
    first.set_xlim(EXP_LENGTHS[0] / 1.2, EXP_LENGTHS[-1] * 1.2)
    first.set_xticks(
        EXP_LENGTHS, [str(n) if n in SCHEDULE_XLABELS else "" for n in EXP_LENGTHS]
    )
    first.minorticks_off()
    first.set_ylim(SCHEDULE_YLIM)
    first.set_yticks(SCHEDULE_YTICKS)
    # Just taller than the axes, so it hangs into the bottom margin, which has
    # the room, rather than off the top of the figure, which has none.
    first.set_ylabel("speedup vs LIBXSMM", y=0.45)
    first.legend(loc="lower left")
    # One x label for the row, centred under all of its axes.
    fig.supxlabel(
        "FP32 elements",
        x=(first.get_position().x0 + axes[0, -1].get_position().x1) / 2,
        y=0,
        va="bottom",
        fontsize=plt.rcParams["axes.labelsize"],
    )
    # No crop: the margins are fixed, so the figure is exactly a column wide.
    save(fig, output_path, tight=False)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        nargs="+",
        help=(
            "FP32 exp JSONL measurements; with --schedules, one panel for each of "
            f"{', '.join(SCHEDULE_MACHINES)}, ignoring other machines"
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--schedules",
        action="store_true",
        help="compare the fixed quintic Horner and Estrin schedules",
    )
    args = parser.parse_args()
    dfs = [pd.read_json(path, lines=True) for path in args.input]
    if args.schedules:
        by_machine = {str(df["machine"].iloc[0]): df for df in dfs}
        missing = [m for m in SCHEDULE_MACHINES if m not in by_machine]
        if missing:
            parser.error(f"no schedule measurements for {', '.join(missing)}")
        plot_exp_schedules(
            [by_machine[m] for m in SCHEDULE_MACHINES], output_path=args.output
        )
    elif len(dfs) == 1:
        plot_exp(dfs[0], output_path=args.output)
    else:
        parser.error("only --schedules takes more than one input")


if __name__ == "__main__":
    main()
