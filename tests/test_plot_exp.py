import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from autotuner.plot_exp import exp_metrics, plot_exp


def measurements() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "machine": "tower",
            "kernel": "exp",
            "dtype": "f32",
            "degree": degree,
            "approximation": "libxsmm-cubic" if degree == 3 else "libxsmm-quintic",
            "elements": length,
            "variant": "libxsmm",
            "time": length * cost,
            "repeat": repeat,
        }
        for degree, costs in ((3, (9, 2, 4)), (5, (6, 8, 7)))
        for length in (16, 32, 64, 128, 256, 512, 1024)
        for repeat, cost in enumerate(costs, 1)
    )


def test_exp_uses_the_minimum_of_three_at_each_length_and_degree() -> None:
    result = exp_metrics(measurements())
    assert len(result) == 14
    assert result["cycles_per_element"].tolist() == [2] * 7 + [6] * 7
    assert result["repeat"].tolist() == [2] * 7 + [1] * 7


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
    with pytest.raises(ValueError, match="matching degree"):
        exp_metrics(df.assign(approximation="libxsmm-cubic"))
    with pytest.raises(ValueError, match="three sweeps"):
        exp_metrics(df.drop(columns="repeat"))
    with pytest.raises(ValueError, match="three sweeps"):
        exp_metrics(df.query("repeat != 2"))
    with pytest.raises(ValueError, match="three sweeps"):
        exp_metrics(pd.concat([df, df.iloc[:1]]))
    df.loc[0, "time"] = float("nan")
    with pytest.raises(ValueError, match="finite and positive"):
        exp_metrics(df)


def test_shared_axes_include_both_degrees(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plt, "show", lambda: None)
    plot_exp(measurements())
    fig = plt.gcf()
    try:
        assert len(fig.axes) == 2
        for ax, cost in zip(fig.axes, (2, 6), strict=True):
            assert [line.get_label() for line in ax.lines] == ["LIBXSMM"]
            lower, upper = ax.get_ylim()
            for line in ax.lines:
                values = np.asarray(line.get_ydata())
                assert values.tolist() == [cost] * 7
                assert lower <= values.min()
                assert values.max() < upper
    finally:
        plt.close(fig)
