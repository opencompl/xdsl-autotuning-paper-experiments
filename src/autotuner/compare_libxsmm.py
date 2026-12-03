"""Check that xdsl_libxsmm emits the same instructions as libxsmm itself.

The two outputs cannot be compared as text: libxsmm writes AT&T inline assembly
inside a C function, with escaped `%%` and numeric labels, while xDSL writes an
Intel-syntax `.S` file. Both are therefore assembled with llvm-mc and
disassembled with llvm-objdump, so each instruction is spelled one way.
Branch targets become instruction indices, so one extra instruction does not
change every later jump.
"""

import difflib
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

_INLINE_ASM_LINE = re.compile(
    r'^\s*(?:__asm__ __volatile__\()?"(.*)\\n\\t"\s*$', re.MULTILINE
)
_DISASSEMBLED = re.compile(r"\s*([0-9a-f]+):\s+([^#\n]*)")
_BRANCH = re.compile(r"(j\w+) (0x[0-9a-f]+)")
_COMMUTATIVE = re.compile(
    r"(vfmadd231p[sd]|vaddp[sd]|vmulp[sd]) (\S+), ([xyz]mm\d+), ([xyz]mm\d+)"
)


def libxsmm_asm(c_source: str) -> str:
    """The kernel of a libxsmm_gemm_generator C file as plain AT&T assembly."""
    lines = [
        line.replace("%%", "%").replace("%{", "{").replace("%}", "}")
        for line in _INLINE_ASM_LINE.findall(c_source)
        # `movq %0, %%rdi` and friends load the C arguments into registers;
        # the xDSL kernel receives them there per the calling convention.
        if not re.search(r"%\d", line)
    ]
    return ".text\n" + "\n".join(lines) + "\n"


def instructions(asm: str, commute: bool = False) -> list[str]:
    """
    Assemble and disassemble `asm` into one Intel-syntax line per instruction.

    With `commute`, the two register sources of commutative vector arithmetic
    are sorted, so `vfmadd231pd z0, z1, z2` equals `vfmadd231pd z0, z2, z1`.
    """
    with tempfile.TemporaryDirectory() as tmp:
        source, obj = Path(tmp, "kernel.s"), Path(tmp, "kernel.o")
        source.write_text(asm)
        subprocess.run(
            ["llvm-mc", "-triple=x86_64-unknown-linux-gnu", "-filetype=obj"]
            + ["-o", str(obj), str(source)],
            check=True,
        )
        listing = subprocess.run(
            ["llvm-objdump", "-d", "--no-show-raw-insn", "-M", "intel", str(obj)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    decoded = [
        (int(address, 16), " ".join(text.split()))
        for address, text in _DISASSEMBLED.findall(listing)
    ]
    index_of = {address: i for i, (address, _) in enumerate(decoded)}
    result: list[str] = []
    for _, text in decoded:
        text = re.sub(r"\s*<.*>$", "", text)
        if branch := _BRANCH.fullmatch(text):
            text = f"{branch[1]} .L{index_of[int(branch[2], 16)]}"
        if commute and (op := _COMMUTATIVE.fullmatch(text)):
            text = f"{op[1]} {op[2]}, " + ", ".join(sorted((op[3], op[4])))
        result.append(text)
    # libxsmm's kernel falls through to the end of its C wrapper.
    if result and result[-1] == "ret":
        result.pop()
    return result


def generate(
    m: int, n: int, k: int, dtype: str, arch: str, tmp: Path
) -> tuple[str, str]:
    """Generate one GEMM with both generators; return (libxsmm, xDSL) assembly."""
    precision = {"f32": "SP", "f64": "DP"}[dtype]
    args = [str(d) for d in (m, n, k, m, k, m)] + ["1", "1", "1", "1", arch, "nopf"]
    c_file, mlir_file, asm_file = tmp / "libxsmm.c", tmp / "xdsl.mlir", tmp / "xdsl.S"
    # Both generators append to their output file.
    for path in (c_file, mlir_file):
        path.unlink(missing_ok=True)
    for generator, output in (
        ("libxsmm_gemm_generator", c_file),
        ("libxsmm-gemm", mlir_file),
    ):
        subprocess.run(
            [generator, "dense", str(output), "matmul", *args, precision],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    # Without x86-prologue-epilogue-insertion: that pass adds the System V
    # callee-save around the kernel, which the inline asm leaves to the C compiler.
    subprocess.run(
        ["xdsl-opt", str(mlir_file), "-t", "x86-asm", "-o", str(asm_file)], check=True
    )
    return libxsmm_asm(c_file.read_text()), asm_file.read_text()


def diff(
    m: int, n: int, k: int, dtype: str = "f64", arch: str = "skx", commute: bool = False
) -> list[str]:
    """Unified diff from libxsmm's instructions to xdsl_libxsmm's; empty if equal."""
    with tempfile.TemporaryDirectory() as tmp:
        libxsmm, xdsl = generate(m, n, k, dtype, arch, Path(tmp))
    return list(
        difflib.unified_diff(
            instructions(libxsmm, commute),
            instructions(xdsl, commute),
            "libxsmm",
            "xdsl_libxsmm",
            lineterm="",
            n=2,
        )
    )


def main(argv: Sequence[str] | None = None) -> None:
    from argparse import ArgumentParser

    parser = ArgumentParser(
        description="Diff the instructions of libxsmm and xdsl_libxsmm for one GEMM."
    )
    parser.add_argument("m", type=int)
    parser.add_argument("n", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("--dtype", choices=["f32", "f64"], default="f64")
    parser.add_argument("--arch", default="skx", help="libxsmm arch code")
    parser.add_argument(
        "--commute",
        action="store_true",
        help="ignore the order of commutative register sources",
    )
    args = parser.parse_args(argv)
    lines = diff(args.m, args.n, args.k, args.dtype, args.arch, args.commute)
    print("\n".join(lines) if lines else "identical")
    sys.exit(1 if lines else 0)
