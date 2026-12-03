import shutil

import pytest

from autotuner.compare_libxsmm import diff

TOOLS = ("libxsmm_gemm_generator", "llvm-mc", "llvm-objdump")


# Full vector tiles, masked remainders, single elements, K loops, and N blocking.
@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in TOOLS), reason="needs libxsmm and LLVM"
)
@pytest.mark.parametrize("dtype", ["f32", "f64"])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1),
        (8, 6, 4),
        (3, 5, 7),
        (16, 16, 16),
        (17, 13, 9),
        (40, 30, 100),
        (5, 50, 3),
    ],
)
def test_xdsl_libxsmm_matches_libxsmm(shape: tuple[int, int, int], dtype: str) -> None:
    lines = diff(*shape, dtype=dtype)
    assert not lines, "\n".join(lines)
