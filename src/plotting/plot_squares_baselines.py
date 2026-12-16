"""A sweep over square matmuls, our kernels and the vendor libraries together.

    uv run plot-squares-baselines data/rapper/f64.squares.jsonl \\
        --output plots/f64.squares_baselines.rapper.pdf

It draws MKL and AOCL alongside the kernels we generate, so one panel answers
both questions at once: what the register allocator costs against LIBXSMM, and
where all of that lands against the vendor libraries.

The paper puts four of these -- f32 and f64 of two machines -- in a 2x2 grid
spanning the page width, and the four carry axes of exactly the same size.
``GRID_COLUMNS`` and ``GRID_ROWS`` say where each panel sits, and a panel works
out from its own machine and data type which axes it labels: only the left
column labels the y axis and only the bottom row the x axis.  An unlabelled
axis drops both its name and its tick labels, since its neighbour in the grid
already carries them.  A panel outside the grid stands alone and labels both.
The legend is a figure of its own (``--legend-only``) to be set underneath all
four.

The room a dropped label leaves is given back rather than kept as white: the
margins are fixed in inches, but which margins depends on the labels, so a
panel without them is a smaller file around the same axes.  Panels that share
a row share their x labels and so their height, and panels that share a column
share their y labels and so their width, which keeps the grid aligned -- but
the four files are not the same size, so the paper has to set them at their
natural size rather than scale each to half the text width.

The panel names the machine it measured, since four of them share a caption:
the microarchitecture and the data type sit in the bottom right corner of the
axes, on a translucent patch so a curve passing under them still reads.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import Bbox

from eval.machines import MACHINES
from plotting.plot_data import best_of_repeats
from plotting.plot_style import (
    GRID,
    INK_MUTED,
    PAGE_WIDTH,
    LineStyle,
    save,
    use_paper_style,
    variant_style,
)
from plotting.plot_throughput import result_machine_label

# The implementations this figure puts side by side, in legend order: LIBXSMM
# first, then everything we generate from its schedule, then the two vendor
# libraries.  The legend that goes under the grid is built from exactly this
# order.
VARIANTS = (
    "libxsmm",
    "xdsl_libxsmm",
    "compxsmm",
    "compxsmm_manual",
    "compxsmm_plusnarrow",
    "libxtcmm",
    "compxsmm_llvm",
    "mkl",
    "aocl",
)

# The variants the legend gathers as ours: everything xDSL generates from
# LIBXSMM's schedule with its own register allocator.
OURS = (
    "xdsl_libxsmm",
    "compxsmm",
    "compxsmm_manual",
    "compxsmm_plusnarrow",
    "compxsmm_llvm",
)

# The patch behind them: just darker than the page, so it groups without
# boxing.
OURS_PATCH = "#efeeea"

# The paper's grid: the machines across, left to right, and the data types
# down, top to bottom.
GRID_COLUMNS = ("rapper", "chartreuse7")
GRID_ROWS = ("f32", "f64")

# Width of a panel's axes, in inches.  Two panels side by side, with their
# labels and the gap between them, take up the page width.
AXES_WIDTH = 2.96

# Top of the % of peak axis: 100 is the top gridline, with just enough room
# above it that the curves touching peak are not clipped by the frame.
Y_TOP = 104.0
Y_TICKS = (0, 25, 50, 75, 100)

# Ticks on the size axis: the ends, and every sixteenth size between them.
X_TICKS = (1, 16, 32, 48, 64)

# Panel height as a fraction of the width of its axes.  Much wider than it is
# tall: four of these stacked two deep, plus the legend strip, have to leave
# the page room for the text around them, and the curves are read for where
# they sit against peak rather than for small differences in height.
PANEL_ASPECT = 0.34

# Margins in inches: the y label and its ticks on the left, the size label and
# its ticks underneath, and on the other two sides the overhang of the end tick
# labels -- the panel's name is inside the axes, not over them.  An axis the
# panel does not label keeps only ``MARGIN_BARE`` on its side: room for the tick
# marks and for half of the other axis's end tick label ("0" below the frame,
# "1" left of it).  Each is fitted to its ink plus a hundredth of an inch.  The
# margins are fixed rather than cropped to the ink, so a panel's size depends
# only on which axes it labels, never on its data.
MARGIN_LEFT = 0.355
MARGIN_RIGHT = 0.065
MARGIN_TOP = 0.01
MARGIN_BOTTOM = 0.28
MARGIN_BARE = 0.065

# The width of a panel that labels its y axis.
PANEL_WIDTH = AXES_WIDTH + MARGIN_LEFT + MARGIN_RIGHT

# This figure's own strokes, overriding the shared palette's color and dash
# pattern: (color, linestyle, linewidth).  The baselines are thin solid lines,
# LIBXSMM and XTC in blues and the vendor libraries in greys, so they read as
# the backdrop; ours are dashed in greens between #b2df8a and #33a02c, each
# with its own dash pattern.  All strokes are thin, so curves a fraction of a
# percent apart still draw side by side rather than on top of each other.
# CompXSMM+extended, generally the fastest of ours, is the darkest green, the
# widest stroke, and drawn on top.
STROKES: dict[str, tuple[str, LineStyle, float]] = {
    "libxsmm": ("#1f78b4", "-", 0.5),
    "libxtcmm": ("#a6cee3", "-", 0.5),
    "mkl": ("#cacaca", "-", 0.5),
    "aocl": ("#827b7b", "-", 0.5),
    "xdsl_libxsmm": ("#99d277", (0, (1, 1.5)), 0.6),
    "compxsmm": ("#66b952", (0, (4, 1.5, 1, 1.5)), 0.6),
    "compxsmm_manual": ("#7fc664", (0, (2, 1.5)), 0.6),
    "compxsmm_llvm": ("#4cad3f", (0, (4, 1.5, 1, 1.5, 1, 1.5)), 0.6),
    "compxsmm_plusnarrow": ("#33a02c", (0, (6, 2)), 0.9),
}

# The curve drawn above all the others.
PROMINENT = "compxsmm_plusnarrow"


def stroke(variant: str) -> dict[str, Any]:
    """Plot kwargs for ``variant`` in this figure: its label and stroke."""
    style = variant_style(variant)
    if variant in STROKES:
        color, linestyle, linewidth = STROKES[variant]
        style |= {"color": color, "linestyle": linestyle, "linewidth": linewidth}
    return style


# Where the panel's name sits, in axes coordinates, and how much room its
# patch leaves around the text.  The bottom right corner is the one the curves
# leave alone: they climb away from the origin and stay high, and the slowest
# of them is still above this by the time it reaches the right hand edge.
LABEL_POSITION = (0.97, 0.04)
LABEL_PAD = 0.28

# The patch under the name is translucent rather than opaque: where a curve
# does pass beneath it, it should show through rather than be cut in two.
LABEL_ALPHA = 0.78

# The paper's name for each machine family, so a panel's name says what the
# hardware is rather than which host it was measured on.  A family that is not
# named here falls back to its own key.
MICROARCHITECTURES = {
    "zen4": "Zen 4",
    "zen5": "Zen 5",
    "cascadelake": "Cascade Lake",
    "emeraldrapids": "Emerald Rapids",
    "sapphirerapids": "Sapphire Rapids",
    "icelake-server": "Ice Lake",
    "skylake-avx512": "Skylake-SP",
    "apple-m2-max": "Apple M2 Max",
    "generic-x86-64": "x86-64",
}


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


def sizes(df: pd.DataFrame) -> list[int]:
    """The sizes the dataset measured, refusing one that is not square."""
    if not (df["M"].eq(df["N"]) & df["M"].eq(df["K"])).all():
        raise ValueError("this figure needs a dataset whose shapes all have M = N = K")
    return sorted(df["M"].unique())


def microarchitecture(df: pd.DataFrame) -> str:
    """The display name of the microarchitecture the dataset was measured on.

    The family is read from the machine configuration rather than from the
    dataset's own ``family`` column, so the name a panel shows is the one the
    rest of the harness agrees on.
    """
    machine, _ = result_machine_label(df)
    family = MACHINES[machine].family
    return MICROARCHITECTURES.get(family, family)


def dtype(df: pd.DataFrame) -> str:
    """The data type the dataset holds fixed, e.g. ``f64``."""
    dtypes = set(df["dtype"])
    if len(dtypes) != 1:
        raise ValueError(f"one dtype per figure, got {sorted(dtypes)}")
    (value,) = dtypes
    return str(value)


def grid_labels(df: pd.DataFrame) -> tuple[bool, bool] | None:
    """Which axes the panel labels in the paper's grid, as (x, y).

    The bottom row labels the x axis and the left column the y axis; the rest
    inherit them from their neighbours.  ``None`` for a panel outside the grid.
    """
    machine, _ = result_machine_label(df)
    row = dtype(df)
    if machine not in GRID_COLUMNS or row not in GRID_ROWS:
        return None
    return row == GRID_ROWS[-1], machine == GRID_COLUMNS[0]


def panel_name(df: pd.DataFrame) -> str:
    """What the panel measured: the microarchitecture and the data type."""
    return f"{microarchitecture(df)} · {dtype(df)}"


def label_panel(
    ax: Axes,
    text: str,
    *,
    position: tuple[float, float] = LABEL_POSITION,
    va: str = "bottom",
) -> None:
    """Name the panel inside its own axes, in the corner the curves leave free.

    Four of these share one caption, so each has to say which machine and data
    type it is.  It goes in the axes rather than above them: a title over the
    frame costs the grid a band of height per row, and with the panels this
    small that band is worth more to the curves.  ``position`` (in axes
    coordinates, the label's right edge) and ``va`` move it for a figure that
    has room elsewhere.
    """
    x, y = position
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="right",
        va=va,
        # Above the curves, so the patch covers them rather than the reverse.
        zorder=3,
        bbox={
            "facecolor": "white",
            "alpha": LABEL_ALPHA,
            "edgecolor": GRID,
            "linewidth": 0.4,
            "boxstyle": f"round,pad={LABEL_PAD}",
        },
    )


def panel_figure(
    *, width: float = PANEL_WIDTH, xlabel: bool = True, ylabel: bool = True
) -> tuple[Figure, Any]:
    """One panel, with its margins sized in inches.

    ``tight_layout`` is deliberately not used: sizing the margins here is what
    gives every panel of the grid an axes of the same size, whichever labels it
    was asked for.  ``width`` is that of a panel labelling its y axis; one that
    does not is narrower by the margin it gives back, around the same axes.
    """
    use_paper_style()

    axes_width = width - MARGIN_LEFT - MARGIN_RIGHT
    left = MARGIN_LEFT if ylabel else MARGIN_BARE
    bottom = MARGIN_BOTTOM if xlabel else MARGIN_BARE
    width = axes_width + left + MARGIN_RIGHT
    height = axes_width * PANEL_ASPECT + MARGIN_TOP + bottom

    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(
        left=left / width,
        right=1 - MARGIN_RIGHT / width,
        bottom=bottom / height,
        top=1 - MARGIN_TOP / height,
    )
    return fig, ax


def draw(
    ax: Axes,
    df: pd.DataFrame,
    variants: Sequence[str],
    *,
    xlabel: bool = True,
    ylabel: bool = True,
) -> None:
    """Draw one curve per variant, over the sizes the dataset measured."""
    measured = sizes(df)
    ax.set_xlim(measured[0], measured[-1])
    ax.set_ylim(0, Y_TOP)

    # Peak, as a hairline rather than a dashed key of its own: at this size a
    # dash pattern reads as another curve, and the top tick already names it.
    ax.axhline(100, linewidth=0.3, color=GRID, zorder=1)

    for variant in variants:
        group = df[df["variant"] == variant]
        assert isinstance(group, pd.DataFrame)
        if group.empty:
            continue
        group = group.sort_values("M")
        # No markers: sixty-four of them per curve would cover the curve
        # itself, so color, dash pattern and stroke width carry the
        # distinction.
        style: dict[str, Any] = stroke(variant) | {"marker": "none"}
        zorder = 2.5 if variant == PROMINENT else 2
        ax.plot(group["M"], group["percent"], zorder=zorder, **style)

    ax.set_xticks(list(X_TICKS))
    ax.set_yticks(list(Y_TICKS))
    # In the grid one labelled axis per row and per column is enough, so a
    # panel asked to drop an axis's name drops its tick labels with it.  The
    # ticks and gridlines stay, so the panels still read against each other.
    if xlabel:
        ax.set_xlabel("problem size (M = N = K)")
    else:
        ax.tick_params(axis="x", labelbottom=False)
    if ylabel:
        ax.set_ylabel("% of peak")
    else:
        ax.tick_params(axis="y", labelleft=False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linewidth=0.4, color=GRID)
    ax.set_axisbelow(True)


def plot_squares_baselines(
    df: pd.DataFrame,
    *,
    variants: Sequence[str] = VARIANTS,
    width: float = PANEL_WIDTH,
    xlabel: bool | None = None,
    ylabel: bool | None = None,
    title: bool = True,
    output_path: Path | None = None,
) -> None:
    """Plot % of peak against square problem size, one curve per variant.

    ``xlabel`` and ``ylabel`` default to the panel's place in the paper's grid,
    or to both for a panel outside it.
    """
    # The minimum is taken after the measured rows are picked out, so an
    # unmeasured 0 cannot win a sample's minimum.
    df = best_of_repeats(percent_of_peak(df))
    labels = grid_labels(df)
    grid_x, grid_y = labels or (True, True)
    xlabel = grid_x if xlabel is None else xlabel
    ylabel = grid_y if ylabel is None else ylabel
    # A grid panel missing a curve would leave the paper's figure incomplete;
    # a panel on its own draws whichever of them its machine measured.
    missing = [v for v in variants if v not in set(df["variant"])]
    if missing and labels is not None:
        raise ValueError(f"the dataset has no samples for {missing}")

    fig, ax = panel_figure(width=width, xlabel=xlabel, ylabel=ylabel)
    draw(ax, df, variants, xlabel=xlabel, ylabel=ylabel)
    if title:
        label_panel(ax, panel_name(df))

    # No crop: the margins already fit the labels the panel carries, and a
    # crop to the ink would make the size depend on where the tick labels
    # overhang, knocking a row of panels out of line.
    save(fig, output_path, tight=False)


def plot_legend(
    *,
    variants: Sequence[str] = VARIANTS,
    width: float = PAGE_WIDTH,
    output_path: Path | None = None,
) -> None:
    """The legend on its own, two rows, to be set underneath the grid of panels.

    The keys are built from the palette rather than harvested from a panel, so
    the order is the caller's and the strip does not depend on which panel it
    is placed under.  Our implementations come first, gathered on a grey
    rounded patch with "ours" set quietly up its side; the rest follow
    ungrouped, with no frame, so the patch is the only grouping the strip has.
    """
    use_paper_style()

    def keys(group: Sequence[str]) -> tuple[list[Line2D], list[str]]:
        handles: list[Line2D] = []
        labels: list[str] = []
        for variant in group:
            style = stroke(variant)
            handles.append(
                Line2D(
                    [],
                    [],
                    color=str(style["color"]),
                    linestyle=style["linestyle"],
                    linewidth=style.get("linewidth", 1.0),
                )
            )
            labels.append(str(style["label"]))
        return handles, labels

    ours = [v for v in variants if v in OURS]
    others = [v for v in variants if v not in OURS]

    # Two rows, so each group takes half as many columns as it has keys.
    fig = plt.figure(figsize=(width, 0.45))
    font = float(plt.rcParams["legend.fontsize"])
    spacing = float(plt.rcParams["legend.labelspacing"])

    # Our group is one legend per row rather than one legend of two rows, so
    # that a shorter second row is centred under the first instead of starting
    # at its left.  Each row keeps half the style's row spacing as its border,
    # so together they sit as far apart as the rows of one legend.
    split = -(-len(ours) // 2)
    rows = [
        fig.legend(
            *keys(group),
            ncol=len(group),
            loc=loc,
            bbox_to_anchor=(0.3, 0.5),
            borderaxespad=0.0,
            borderpad=spacing / 2,
            frameon=False,
        )
        for group, loc in (
            (ours[:split], "lower center"),
            (ours[split:], "upper center"),
        )
        if group
    ]

    # The patch goes behind both rows, and the rest is laid out from where it
    # ends, which is only known once the rows have been drawn.  It is placed in
    # figure coordinates like the rows, so the crop on saving moves it with
    # them.  Those stretch differently across and up, so the box style's
    # padding and rounding are given across and scaled up by the aspect; both
    # are in font sizes, like the rest of the legend's spacing.
    fig.canvas.draw()
    union = Bbox.union([row.get_window_extent() for row in rows])
    patch = union.transformed(fig.transFigure.inverted())
    fig_width, fig_height = fig.get_size_inches()
    pad_x = 0.4 * font / 72 / fig_width
    fig.patches.append(
        FancyBboxPatch(
            (patch.x0, patch.y0),
            patch.width,
            patch.height,
            boxstyle=f"round,pad={pad_x},rounding_size={1.5 * pad_x}",
            mutation_aspect=fig_width / fig_height,
            facecolor=OURS_PATCH,
            edgecolor="none",
            transform=fig.transFigure,
            figure=fig,
            zorder=-1,
        )
    )

    # The group's name runs up the patch's left edge, beside it.
    fig.text(
        patch.x0 - pad_x - 0.004,
        (patch.y0 + patch.y1) / 2,
        "ours",
        ha="right",
        va="center",
        rotation=90,
        style="italic",
        fontsize="small",
        color=INK_MUTED,
    )
    if others:
        fig.legend(
            *keys(others),
            ncol=-(-len(others) // 2),
            loc="center left",
            bbox_to_anchor=(patch.x1 + pad_x + 0.02, 0.5),
            borderaxespad=0.0,
            frameon=False,
        )

    # A tight crop here, unlike the panels: the strip should be exactly as wide
    # as its keys so it can be centred under the grid.
    save(fig, output_path)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Plot % of peak against square problem size, our kernels and the "
            "vendor libraries in one panel."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        help="Input JSONL data file (not needed with --legend-only)",
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=None,
        help=f"Variant to draw, repeatable (default: {' '.join(VARIANTS)})",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=None,
        help=(
            "Figure width in inches "
            f"(default: {PANEL_WIDTH:.3g} for a panel, {PAGE_WIDTH:.3g} for the legend)"
        ),
    )
    parser.add_argument(
        "--xlabel",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Label the size axis and its ticks (default: bottom row of the grid)",
    )
    parser.add_argument(
        "--ylabel",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Label the %% of peak axis and its ticks (default: left column)",
    )
    parser.add_argument(
        "--title",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Name the panel with its microarchitecture and data type",
    )
    parser.add_argument(
        "--legend-only",
        action="store_true",
        help="Draw the legend alone, page wide, instead of a panel",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output plot file (optional, if not set the plot is only shown)",
    )
    args = parser.parse_args()

    variants = args.variant or VARIANTS

    if args.legend_only:
        plot_legend(
            variants=variants,
            width=args.width if args.width is not None else PAGE_WIDTH,
            output_path=args.output,
        )
        return

    if args.input is None:
        parser.error("an input dataset is required unless --legend-only is given")

    df = pd.read_json(args.input, lines=True)
    plot_squares_baselines(
        df,
        variants=variants,
        width=args.width if args.width is not None else PANEL_WIDTH,
        xlabel=args.xlabel,
        ylabel=args.ylabel,
        title=args.title,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
