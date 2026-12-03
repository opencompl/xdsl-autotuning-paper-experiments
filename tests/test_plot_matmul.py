import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from plotting.plot_grid import main as grid_main
from plotting.plot_squares_baselines import VARIANTS, plot_squares_baselines


@pytest.mark.parametrize("max_m", [12, 32])
def test_grid_uses_recorded_selections_and_rejects_stale_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_m: int
) -> None:
    monkeypatch.setattr(plt, "show", lambda: None)
    variants = (
        "libxsmm-skx-fsdbcst",
        "libxsmm-skx-nofsdbcst",
        "llvm-skx-narrow-fsdbcst",
        "libxsmm-skx-nofsdbcst-narrowtail",
        "libxsmm-skx-fsdbcst-zen4",
    )
    df = pd.DataFrame(
        {
            "M": m,
            "N": 1,
            "K": k,
            "variant": variant,
            "time": 10 * (index + 1) * ((m + 2) / 2) * scale * repeat,
            "flops": 120,
            "peak": 10,
        }
        for m in (2, 6, 10, 14)
        for k, scale in ((1, 1), (3, 2))
        for index, variant in enumerate(variants)
        for repeat in (3, 0, 1, 2)
    )
    path = tmp_path / "f64.nanokernel_grid.jsonl"
    df.to_json(path, orient="records", lines=True)
    metadata = path.with_suffix(".plot.json")
    metadata.write_text(
        json.dumps(
            {
                "source_revision": "historical-experiment",
                "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "picks": {
                    "2": variants[2],
                    "6": variants[4],
                    "10": variants[3],
                    "14": variants[1],
                },
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["plot-grid", str(path), "--max-m", str(max_m)])
    grid_main()
    fig = plt.gcf()
    try:
        expected = [[20, 10], [6, 3], [5, 2.5]]
        if max_m == 32:
            expected.append([7.5, 3.75])
        assert len(fig.axes) == len(expected)
        for ax, values in zip(fig.axes, expected, strict=True):
            # First stroke is the recorded pick, followed by the five kernels.
            assert len(ax.lines) == 6
            np.testing.assert_allclose(np.asarray(ax.lines[0].get_ydata()), values)
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), [1, 3])
        assert "CompXSMM+narrow pick" in [t.get_text() for t in fig.legends[0].texts]
    finally:
        plt.close(fig)

    # Replacing measurements must not reuse the historical highlight.
    legacy = df[df["variant"].isin(variants[:3])]
    legacy.to_json(path, orient="records", lines=True)
    with pytest.raises(ValueError, match="selections do not match the dataset"):
        grid_main()
    metadata.unlink()
    grid_main()
    fig = plt.gcf()
    try:
        assert all(len(ax.lines) == 3 for ax in fig.axes)
        assert len(fig.legends[0].texts) == 3
    finally:
        plt.close(fig)


def test_combined_panels_use_recorded_metadata_and_keep_equal_axes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(plt, "show", lambda: None)
    df = pd.DataFrame(
        {
            "machine": "unconfigured-host",
            "family": "sapphirerapids",
            "dtype": "f64",
            "M": m,
            "N": m,
            "K": m,
            "variant": variant,
            "time": (index + 1) * cost * repeat,
            "flops": flops,
            "peak": 4,
        }
        for m, cost, flops in ((1, 1, 2), (64, 3, 8))
        for index, variant in enumerate(VARIANTS)
        for repeat in (2, 0, 1)
    )
    axes_sizes = []
    for xlabel, ylabel in ((True, True), (True, False), (False, True), (False, False)):
        plot_squares_baselines(df, xlabel=xlabel, ylabel=ylabel)
        fig = plt.gcf()
        try:
            (ax,) = fig.axes
            assert [t.get_text() for t in ax.texts] == ["Sapphire Rapids · f64"]
            assert bool(ax.get_xlabel()) == xlabel
            assert bool(ax.get_ylabel()) == ylabel
            assert bool(ax.get_xticklabels()) == xlabel
            assert bool(ax.get_yticklabels()) == ylabel
            assert len(ax.lines) == 10  # Nine variants and the peak reference.
            for index, line in enumerate(ax.lines[1:]):
                np.testing.assert_allclose(
                    np.asarray(line.get_ydata()),
                    [50 / (index + 1), (200 / 3) / (index + 1)],
                )
            box = ax.get_position()
            width, height = fig.get_size_inches()
            axes_sizes.append((box.width * width, box.height * height))
        finally:
            plt.close(fig)
    np.testing.assert_allclose(axes_sizes, [axes_sizes[0]] * 4)
    with pytest.raises(ValueError, match="one machine"):
        plot_squares_baselines(pd.concat([df, df.assign(machine="other-host")]))
    plt.close("all")
