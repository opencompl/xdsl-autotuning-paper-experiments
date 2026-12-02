import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from autotuner.plot_exp import SCHEDULE_YLIM, exp_metrics, plot_exp, plot_exp_schedules
from autotuner.plot_style import COLUMN_WIDTH


def measurements() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "machine": "tower",
            "kernel": "exp",
            "dtype": "f32",
            "degree": degree,
            "approximation": "libxsmm-cubic" if degree == 3 else "libxsmm-quintic",
            "elements": length,
            "variant": variant,
            "time": length * cost,
            "measurement": "paired-fixed-v2",
            "placement_offset": 0,
            "repeat": repeat,
            "order": (repeat - 1) % 2,
            "code_address": hex(0x1000 * repeat),
        }
        for degree, variants in (
            (
                3,
                (
                    ("libxsmm", (42, 1, 8)),
                    ("compxsmm", (3, 9, 2)),
                ),
            ),
            (
                5,
                (
                    ("libxsmm", (8, 12, 10)),
                    ("compxsmm", (6, 4, 9)),
                ),
            ),
        )
        for length in (16, 32, 64, 128, 256, 512, 1024)
        for variant, costs in variants
        for repeat, cost in enumerate(costs, 1)
    )


def test_exp_uses_the_minimum_of_three_independently_for_each_variant() -> None:
    result = exp_metrics(measurements())
    assert len(result) == 28
    baseline = result[result["variant"] == "libxsmm"]
    ours = result[result["variant"] == "compxsmm"]
    assert baseline["cycles_per_element"].tolist() == [1] * 7 + [8] * 7
    assert baseline["speedup"].tolist() == [1] * 14
    assert ours["cycles_per_element"].tolist() == [2] * 7 + [4] * 7
    assert ours["speedup"].tolist() == [1 / 2] * 7 + [2] * 7
    assert ours["repeat"].tolist() == [3] * 7 + [2] * 7


def test_exp_rejects_incomplete_or_invalid_measurements() -> None:
    df = measurements()
    with pytest.raises(ValueError, match="seven exp lengths"):
        subset = df[df["elements"] != 32]
        assert isinstance(subset, pd.DataFrame)
        exp_metrics(subset)
    with pytest.raises(ValueError, match="both degrees"):
        subset = df[df["degree"] == 3]
        assert isinstance(subset, pd.DataFrame)
        exp_metrics(subset)
    with pytest.raises(ValueError, match="paired variants"):
        subset = df[(df["variant"] != "libxsmm") | (df["degree"] == 3)]
        assert isinstance(subset, pd.DataFrame)
        exp_metrics(subset)
    with pytest.raises(ValueError, match="LIBXSMM baseline"):
        subset = df[df["variant"] == "compxsmm"]
        assert isinstance(subset, pd.DataFrame)
        exp_metrics(subset)
    with pytest.raises(ValueError, match="matching degree"):
        exp_metrics(df.assign(approximation="libxsmm-cubic"))
    with pytest.raises(ValueError, match="paired-fixed-v2"):
        exp_metrics(df.drop(columns="measurement"))
    with pytest.raises(ValueError, match="paired-fixed-v2"):
        exp_metrics(df.assign(measurement="paired-placement-v1"))
    with pytest.raises(ValueError, match="fixed placement"):
        exp_metrics(df.assign(placement_offset=16))
    with pytest.raises(ValueError, match="three sweeps"):
        exp_metrics(df.query("repeat != 2"))
    with pytest.raises(ValueError, match="alternating order"):
        exp_metrics(df.assign(order=0))
    with pytest.raises(ValueError, match="paired variants"):
        exp_metrics(pd.concat([df, df.iloc[:1]]))
    bad_address = df.copy()
    bad_address.loc[0, "code_address"] = "0xdeadbeef"
    with pytest.raises(ValueError, match="same address"):
        exp_metrics(bad_address)
    df.loc[0, "time"] = float("nan")
    with pytest.raises(ValueError, match="finite and positive"):
        exp_metrics(df)


def test_shared_axes_include_both_degrees(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plt, "show", lambda: None)
    plot_exp(measurements())
    fig = plt.gcf()
    try:
        assert len(fig.axes) == 4
        for ax in fig.axes:
            lower, upper = ax.get_ylim()
            for line in ax.lines:
                values = np.asarray(line.get_ydata())
                assert lower <= values.min()
                assert values.max() < upper
    finally:
        plt.close(fig)


def test_schedule_plot_requires_and_compares_the_three_quintic_curves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(plt, "show", lambda: None)
    df = measurements().query("degree == 5 and variant == 'libxsmm'")
    horner = df.assign(variant="compxsmm")
    with pytest.raises(ValueError, match="Horner and Estrin"):
        plot_exp_schedules([pd.concat([df, horner], ignore_index=True)])
    estrin = df.assign(variant="compxsmm_estrin", time=df["time"] * 1.25)
    # Retain a control in the data, but not in the three-curve figure.
    control = df.assign(variant="xdsl_libxsmm")
    df = pd.concat([df, horner, estrin, control], ignore_index=True)
    with pytest.raises(ValueError, match="both degrees"):
        exp_metrics(df)
    result = exp_metrics(df, degrees=(5,))
    assert (
        result.query("variant == 'compxsmm_estrin'")["cycles_per_element"].tolist()
        == [10] * 7
    )
    # The panels of the pair share one fixed y range, so a speedup outside it
    # is refused rather than clipped.
    slow = np.where(df["variant"] == "compxsmm_estrin", 2.5, 1.0)
    with pytest.raises(ValueError, match="outside the fixed axis"):
        plot_exp_schedules([df, df.assign(time=df["time"] * slow)])

    other = df.assign(machine="chartreuse7")
    plot_exp_schedules([df, other])
    fig = plt.gcf()
    try:
        first, second = fig.axes
        for ax in (first, second):
            assert [np.asarray(line.get_ydata()).tolist() for line in ax.lines] == [
                [1, 1],
                [1] * 7,
                [0.8] * 7,
            ]
            assert [line.get_linestyle() for line in ax.lines] == ["--", "-", "-"]
            assert ax.get_ylim() == SCHEDULE_YLIM
        assert [line.get_label() for line in first.lines] == [
            "LIBXSMM",
            "Horner",
            "Estrin",
        ]
        # The panels share one y axis, legend and x label, set on the first.
        assert first.get_legend() is not None
        assert second.get_legend() is None
        assert not any(t.get_visible() for t in second.get_yticklabels())
        assert fig.get_size_inches()[0] == pytest.approx(COLUMN_WIDTH, abs=1 / 300)
    finally:
        plt.close(fig)
