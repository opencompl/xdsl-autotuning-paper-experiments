"""A grid of K sweeps over the nano-kernels, one small panel per (M, N) shape.

    uv run plot-grid data/rapper/f64.nanokernel_grid.jsonl \\
        --output plots/f64.nanokernel_grid.rapper.pdf

The figure fits one column of the paper template: M runs down the rows, N runs
across the columns, and inside every panel the x axis is K.  All panels share
their limits, so only the bottom-left one is ticked and the rest are read off
the M and N headers around the grid.  M is the swept dimension and keeps the y
axis, so its six values take the rows and N's seven take the columns: the
figure comes out a column wide and a few inches tall.

The sweep measures M out to four f64 vectors, further than the figure draws:
`M_MAX` cuts the grid off at a vector and a half, past which the rows say the
same thing at the cost of the figure's height.  The rows above it are dropped
from the figure and not from the dataset, so taking them back is a constant
here rather than another pass on the machine.

Sharing the limits also lets the panels butt up against each other with no
whitespace between them.  Every cell tops out at peak, so the hairline two
neighbours share is both their border and their 100% line, and the space the
gaps and the old headroom took goes into the cells instead.

Each curve is one nano-kernel, pinned rather than picked by the heuristic, so
which of them wins at a given tile shape can be read off the grid.  fsdbcst,
fsdbcst zen4 and narrow fsdbcst support one f64 vector of tile M, which is the
matrix's M, so they appear only in the top rows; the rest of the grid is
nofsdbcst and nofsdbcst narrow tail.  fsdbcst and narrow fsdbcst run the same
dataflow on different register banks, so the top rows are where the narrow
bank is paid for or is not: from a full M vector up the narrowest bank
covering the tile *is* the full vector and the two differ only in fsdbcst's
duplicated accumulators, while below it narrow fsdbcst does useful work in
every lane where fsdbcst masks lanes off.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from plotting.plot_data import best_of_repeats
from plotting.plot_style import (
    COLUMN_WIDTH,
    GRID,
    INK,
    INK_MUTED,
    save,
    use_paper_style,
    variant_style,
)

# Historical results can contain kernels the current generator cannot build.
# Keep the presentation order here, independent of the evaluation configuration.
VARIANTS = (
    "libxsmm-skx-fsdbcst",
    "libxsmm-skx-nofsdbcst",
    "llvm-skx-narrow-fsdbcst",
    "libxsmm-skx-nofsdbcst-narrowtail",
    "libxsmm-skx-fsdbcst-zen4",
)

# Behind the pinned curves, a wider solid track follows whichever of them
# CompXSMM+narrow's heuristic picks for the panel's M, so the grid shows what
# that choice costs against the best pinned kernel.  It is drawn from the
# pinned measurements rather than measured on its own. Selections are recorded
# beside the data, never recomputed with the current checkout's heuristic.
PICK_LABEL = "CompXSMM+narrow pick"
PICK_COLOR = "#b2df8a"
PICK_ALPHA = 0.5
PICK_WIDTH_SCALE = 2.5


def recorded_picks(input_path: Path) -> dict[int, str] | None:
    """Read an optional, dataset-bound snapshot of the heuristic's selections."""
    metadata_path = input_path.with_suffix(".plot.json")
    if not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text())
    if metadata["data_sha256"] != hashlib.sha256(input_path.read_bytes()).hexdigest():
        raise ValueError(f"{metadata_path}: selections do not match the dataset")
    return {int(m): variant for m, variant in metadata["picks"].items()}


# The largest M the grid draws a row for.  The dataset sweeps further; rows
# above this are dropped from the figure rather than from the file.
M_MAX = 12

# Top of the % of peak axis, and the ticks drawn below it.  The axis stops at
# peak, so the top of every panel *is* the 100% line and no headroom is spent
# on a ceiling no sample reaches.  There is no middle tick: the key panel's
# row index sits halfway up, between the two.
Y_TOP = 100.0
Y_TICKS = (0, 100)

# Panel height as a fraction of its width.  The panels are butted together, so
# a panel is as tall as it is wide minus the headroom the old ceiling wanted:
# the grid reads as one block of cells rather than forty-two scattered plots.
PANEL_ASPECT = 0.7
PANEL_GAP = 0.0

# Margins in inches: the row indices on the left, the column indices on top,
# the K label and the legend underneath.  The top-left corner where the two
# meet holds the M and N names either side of a diagonal, so neither name
# needs a strip of its own.  The key panel's y tick labels share the left
# margin with the row indices, so it is as wide as "100%".
MARGIN_LEFT = 0.22
MARGIN_RIGHT = 0.04
MARGIN_TOP = 0.24
MARGIN_BOTTOM = 0.64

# The key panel's tick labels are smaller than the body text: they are
# furniture rather than data.  The row and column sizes are larger, since they
# are what every panel is read off, and the M and N names larger again.
HEADER_SIZE = 5.0
SIZE_LABEL_SIZE = 6.5
INDEX_SIZE = 8.0

# Curves are thinner than in a single-panel figure, where a panel is ten times
# this wide, but not so thin that two of them stop being separable.
LINE_WIDTH = 0.65

# The key panel's tick length and label pad, in points.  The row indices are
# set flush with the y tick labels, so they use the same offset from the grid.
TICK_LENGTH = 1.2
TICK_PAD = 1.0

# Length of the corner's diagonal along each axis, in inches.
CORNER_DIAGONAL = 0.21


def percent_of_peak(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``percent`` column holding throughput as a share of machine peak."""
    measured = df[df["time"] > 0].copy()
    assert isinstance(measured, pd.DataFrame)

    peaks = measured["peak"].dropna().unique()
    if len(peaks) != 1:
        raise ValueError(f"expected one peak in the dataset, found {sorted(peaks)}")
    peak = float(peaks[0])
    if peak == 0.0:
        raise ValueError("the dataset has no peak, so % of peak is undefined")

    measured["percent"] = (measured["flops"] / measured["time"]) / peak * 100
    return measured


def grid_figure(
    nrows: int, ncols: int, *, width: float = COLUMN_WIDTH
) -> tuple[Figure, Any]:
    """A column-wide grid of panels, with the margins sized in inches.

    ``tight_layout`` is deliberately not used: the M and N headers are figure
    text placed against these margins, so they have to stay put.
    """
    use_paper_style()

    axes_width = width - MARGIN_LEFT - MARGIN_RIGHT
    panel_width = axes_width / (ncols + (ncols - 1) * PANEL_GAP)
    panel_height = panel_width * PANEL_ASPECT
    axes_height = panel_height * (nrows + (nrows - 1) * PANEL_GAP)
    height = axes_height + MARGIN_TOP + MARGIN_BOTTOM

    fig, axs = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(
        left=MARGIN_LEFT / width,
        right=1 - MARGIN_RIGHT / width,
        bottom=MARGIN_BOTTOM / height,
        top=1 - MARGIN_TOP / height,
        wspace=PANEL_GAP,
        hspace=PANEL_GAP,
    )
    return fig, axs


def draw_panel(
    ax: Axes,
    panel: pd.DataFrame,
    *,
    variants: Sequence[str],
    picked: str | None,
    ks: Sequence[int],
    ticked: bool,
) -> None:
    """Draw one K sweep, ticked only if this is the panel that carries the key.

    ``picked`` is the variant CompXSMM+narrow picks here, traced behind the
    others.
    """
    ax.set_xlim(min(ks) - 0.5, max(ks) + 0.5)
    ax.set_ylim(0, Y_TOP)

    if picked is not None:
        pick = panel[panel["variant"] == picked]
        assert isinstance(pick, pd.DataFrame)
        pick = pick.sort_values("K")
        ax.plot(
            pick["K"],
            pick["percent"],
            color=PICK_COLOR,
            alpha=PICK_ALPHA,
            linewidth=LINE_WIDTH * PICK_WIDTH_SCALE,
            solid_capstyle="round",
            zorder=1,
        )

    for variant in variants:
        group = panel[panel["variant"] == variant]
        assert isinstance(group, pd.DataFrame)
        if group.empty:
            continue
        group = group.sort_values("K")
        style = variant_style(variant) | {
            "marker": "none",
            "linewidth": LINE_WIDTH,
        }
        ax.plot(group["K"], group["percent"], zorder=2, **style)

    # All four spines, hairline: with no gap between panels the box is both
    # the cell's border and, along the top, the peak line the curves approach.
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_linewidth(0.3)
        ax.spines[side].set_color(GRID)

    ax.set_xticks([min(ks), (min(ks) + max(ks)) // 2, max(ks)])
    ax.set_yticks(Y_TICKS)
    if not ticked:
        ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
        return

    # The one key panel: a percent sign on the top tick names the y unit, so
    # no axis label is needed.
    ax.set_yticklabels([f"{t}%" if t == max(Y_TICKS) else str(t) for t in Y_TICKS])
    ax.tick_params(labelsize=HEADER_SIZE, length=TICK_LENGTH, width=0.3, pad=TICK_PAD)
    ax.set_xlabel("K", fontsize=HEADER_SIZE, labelpad=1.0)


def label_grid(fig: Figure, axs: Any, ms: Sequence[int], ns: Sequence[int]) -> None:
    """Write the M and N indices in the margins around the grid.

    ``ms`` indexes the rows and ``ns`` the columns, the way the panels are laid
    out: M is the swept dimension and keeps the y axis.
    """
    width, height = fig.get_size_inches()

    # Column headers, sitting on top of the first row of panels.
    top = axs[0, 0].get_position().y1
    for column, n in enumerate(ns):
        box = axs[0, column].get_position()
        fig.text(
            (box.x0 + box.x1) / 2,
            top + 0.03 / height,
            str(n),
            ha="center",
            va="bottom",
            fontsize=SIZE_LABEL_SIZE,
            color=INK_MUTED,
        )

    # Row labels, right-aligned with the key panel's y tick labels: the last
    # row's index sits between its 0 and 100%.
    left = axs[0, 0].get_position().x0
    row_label_x = left - (TICK_LENGTH + TICK_PAD) / 72 / width
    for row, m in enumerate(ms):
        box = axs[row, 0].get_position()
        fig.text(
            row_label_x,
            (box.y0 + box.y1) / 2,
            str(m),
            ha="right",
            va="center",
            fontsize=SIZE_LABEL_SIZE,
            color=INK_MUTED,
        )

    # The corner above the row indices and left of the column indices, split
    # by a short diagonal running into the grid's corner: M names the rows
    # below it, N the columns to its right.  Both sit tight against the
    # corner, so the corner is no wider than the row indices need.
    def corner(dx: float, dy: float) -> tuple[float, float]:
        """A point ``dx`` inches left of and ``dy`` inches above the corner."""
        return left - dx / width, top + dy / height

    fig.add_artist(
        Line2D(
            *zip(corner(CORNER_DIAGONAL, CORNER_DIAGONAL), corner(0, 0)),
            color=GRID,
            linewidth=0.3,
            transform=fig.transFigure,
        )
    )
    fig.text(
        *corner(0.15, 0.045),
        "M",
        ha="center",
        va="center",
        fontsize=INDEX_SIZE,
        color=INK,
    )
    fig.text(
        *corner(0.05, 0.155),
        "N",
        ha="center",
        va="center",
        fontsize=INDEX_SIZE,
        color=INK,
    )


def legend_below_grid(fig: Figure, variants: Sequence[str], *, show_pick: bool) -> None:
    """One legend for the whole grid, in the bottom margin.

    The keys are built from the palette rather than harvested from a panel, so
    the order is the caller's and an empty panel cannot leave a curve out.
    """
    handles: list[Line2D] = []
    labels: list[str] = []
    for variant in variants:
        style = variant_style(variant)
        handles.append(
            Line2D(
                [],
                [],
                color=str(style["color"]),
                linestyle=style["linestyle"],
                # A touch heavier than the panels: a hairline dash pattern is
                # not readable in a legend key this short.
                linewidth=LINE_WIDTH * 1.5,
            )
        )
        labels.append(str(style["label"]))
    if show_pick:
        handles.append(
            Line2D(
                [],
                [],
                color=PICK_COLOR,
                alpha=PICK_ALPHA,
                linewidth=LINE_WIDTH * PICK_WIDTH_SCALE * 1.5,
            )
        )
        labels.append(PICK_LABEL)

    height = fig.get_size_inches()[1]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03 / height),
        ncol=3,
        columnspacing=0.6,
    )


def plot_grid(
    df: pd.DataFrame,
    *,
    variants: Sequence[str] | None = None,
    picks: Mapping[int, str] | None = None,
    width: float = COLUMN_WIDTH,
    max_m: int = M_MAX,
    output_path: Path | None = None,
) -> None:
    """Plot % of peak against K for every (M, N) in the dataset up to ``max_m``."""
    # The minimum is taken after the measured rows are picked out, so an
    # unmeasured 0 cannot win a sample's minimum.
    df = best_of_repeats(percent_of_peak(df))
    if variants is None:
        variants = [v for v in VARIANTS if v in set(df["variant"])]
    if not variants:
        raise ValueError("the dataset has no known nano-kernel variants")
    missing = [v for v in variants if v not in set(df["variant"])]
    if missing:
        raise ValueError(f"the dataset has no samples for {missing}")

    filtered = df[df["M"] <= max_m]
    assert isinstance(filtered, pd.DataFrame)
    df = filtered
    if df.empty:
        raise ValueError(f"the dataset has no rows with M <= {max_m}")
    ms = sorted(df["M"].unique())
    ns = sorted(df["N"].unique())
    ks = sorted(df["K"].unique())

    if picks is not None:
        for m in ms:
            if m not in picks:
                raise ValueError(f"no recorded selection for M={m}")
            if picks[m] not in set(df.loc[df["M"] == m, "variant"]):
                raise ValueError(f"no measurements for selection {picks[m]} at M={m}")

    fig, axs = grid_figure(len(ms), len(ns), width=width)
    panels = dict(tuple(df.groupby(["M", "N"])))
    for row, m in enumerate(ms):
        for column, n in enumerate(ns):
            panel = panels.get((m, n), df.iloc[:0])
            assert isinstance(panel, pd.DataFrame)
            draw_panel(
                axs[row, column],
                panel,
                variants=variants,
                picked=picks[m] if picks is not None else None,
                ks=ks,
                ticked=(row, column) == (len(ms) - 1, 0),
            )

    label_grid(fig, axs, ms, ns)
    legend_below_grid(fig, variants, show_pick=picks is not None)

    # No tight crop: the margins above were sized to the paper's text width.
    save(fig, output_path, tight=False)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Plot a grid of K sweeps, one panel per (M, N) shape."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input JSONL data file; reads sibling .plot.json selections if present",
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=None,
        help="Variant to draw, repeatable (default: known variants present in data)",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=COLUMN_WIDTH,
        help="Figure width in inches (default: one column of the template)",
    )
    parser.add_argument(
        "--max-m",
        type=int,
        default=M_MAX,
        help=f"Largest M to draw a row for (default: {M_MAX})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output plot file (optional, if not set the plot is only shown)",
    )
    args = parser.parse_args()

    df = pd.read_json(args.input, lines=True)
    plot_grid(
        df,
        variants=args.variant,
        picks=recorded_picks(args.input),
        width=args.width,
        max_m=args.max_m,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
