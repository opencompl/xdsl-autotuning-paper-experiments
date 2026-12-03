import math
from pathlib import Path

import pandas as pd
import pytest

from plotting.matmul_statistics import main, summarize_matmul


def measurements() -> pd.DataFrame:
    # Four cases: f32 sizes 2 and 5, then f64 sizes 2 and 5.
    # The fastest baseline switches from XTC to MKL to LIBXSMM to AOCL.
    times = {
        "libxsmm": (8, 18, 10, 20),
        "libxtcmm": (4, 9, 40, 80),
        "mkl": (16, 6, 80, 160),
        "aocl": (32, 72, 20, 12),
        "compxsmm": (2, 18, 20, 40),
    }
    return pd.DataFrame(
        {
            "machine": machine,
            "dtype": dtype,
            "M": n,
            "N": n,
            "K": n,
            "variant": variant,
            "repeat": repeat,
            "time": time
            * noise
            * (100 if machine == "second" else 1)
            * (0.25 if machine == "second" and variant == "compxsmm" else 1),
        }
        for machine in ("first", "second")
        for variant, costs in times.items()
        for (dtype, n), time in zip(
            (("f32", 2), ("f32", 5), ("f64", 2), ("f64", 5)), costs, strict=True
        )
        for repeat, noise in enumerate((4 if variant == "compxsmm" else 2, 1, 3), 1)
    )


def test_geomeans_use_paired_cases_and_fastest_repeats_per_machine() -> None:
    result = summarize_matmul(measurements()).set_index(["machine", "dtype", "variant"])
    assert len(result) == 2 * 3 * 5
    first = result.loc[("first", "all", "compxsmm")]
    # Best/time = [1, 1/3, 1/2, 3/10]; baseline-best/time = [2, 1/3, 1/2, 3/10].
    assert first.to_dict() == pytest.approx(
        {
            "cases": 4,
            "best_observed_percent": 100 * (1 / 20) ** 0.25,
            "best_baseline_percent": 100 * (1 / 10) ** 0.25,
        }
    )
    assert result.loc[("first", "f32", "compxsmm"), "cases"] == 2
    assert result.loc[("first", "f32", "compxsmm"), "best_observed_percent"] == (
        pytest.approx(100 / math.sqrt(3))
    )
    assert result.loc[("first", "f64", "compxsmm"), "best_observed_percent"] == (
        pytest.approx(100 * math.sqrt(3 / 20))
    )
    assert result.loc[("second", "all", "compxsmm"), "best_observed_percent"] == 100
    # Baseline-only scores must not be capped at 100 or include our own kernels.
    assert result.loc[("second", "all", "compxsmm"), "best_baseline_percent"] == (
        pytest.approx(400 * (1 / 10) ** 0.25)
    )


def test_incomplete_comparison_sets_are_rejected() -> None:
    df = measurements()
    with pytest.raises(ValueError, match="same precision/size cases"):
        summarize_matmul(df.query("not (variant == 'compxsmm' and dtype == 'f32')"))
    with pytest.raises(ValueError, match="missing baselines.*aocl"):
        summarize_matmul(df.query("variant != 'aocl'"))


def test_invalid_inputs_are_rejected() -> None:
    df = measurements()
    with pytest.raises(ValueError, match="nonempty"):
        summarize_matmul(df.iloc[:0])
    with pytest.raises(ValueError, match="missing matmul columns"):
        summarize_matmul(df.drop(columns="machine"))
    with pytest.raises(ValueError, match="square matmuls"):
        summarize_matmul(df.assign(N=3))
    for time in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite and positive|missing values"):
            summarize_matmul(df.assign(time=time))


@pytest.mark.parametrize("suffix", ("csv", "jsonl"))
def test_cli_combines_files_and_exports_the_same_statistics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    suffix: str,
) -> None:
    df = measurements()
    inputs = []
    for dtype, group in df.groupby("dtype"):
        path = tmp_path / f"{dtype}.jsonl"
        group.to_json(path, orient="records", lines=True)
        inputs.append(str(path))
    output = tmp_path / f"statistics.{suffix}"
    monkeypatch.setattr(
        "sys.argv", ["matmul-statistics", *inputs, "--output", str(output)]
    )
    main()
    exported = (
        pd.read_json(output, lines=True) if suffix == "jsonl" else pd.read_csv(output)
    )
    pd.testing.assert_frame_equal(
        exported, summarize_matmul(df), rtol=1e-12, atol=1e-12
    )
    assert "best_observed_percent" in capsys.readouterr().out
