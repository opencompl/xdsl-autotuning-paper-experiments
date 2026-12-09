import json
import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest

from eval import build
from eval.datasets import ExpSample, MatmulSample, machine_file

SAMPLE = MatmulSample(3, 5, 7, "compxsmm", "f64")


@pytest.fixture
def tool(tmp_path: Path) -> build.Toolchain:
    return build.toolchain("rapper", root=tmp_path)


@pytest.fixture
def build_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Mutate a disposable source tree, never the developer's checkout.
    repo = tmp_path / "repo"
    repo.mkdir()
    for directory in ("src", "kernels", "headers"):
        shutil.copytree(
            directory, repo / directory, ignore=shutil.ignore_patterns("__pycache__")
        )
    for name in ("Snakefile", "default.yaml", "pyproject.toml", "uv.lock"):
        shutil.copy2(name, repo / name)
    monkeypatch.chdir(repo)
    return repo


def test_generated_kernels_follow_transitive_sources(
    tool: build.Toolchain, build_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Editable dependency changes matter even when pyproject/uv.lock stay put.
    for package in ("xdsl", "xtc"):
        directory = build_repo / package
        directory.mkdir()
        (directory / "lowering.py").write_text("# initial implementation\n")
        monkeypatch.setattr(import_module(package), "__path__", [str(directory)])

    variants = (
        "xdsl_libxsmm",
        "compxsmm",
        "compxsmm_manual",
        "compxsmm_llvm",
        "libxsmm-skx-fsdbcst",
        "libxtcmm",
    )
    samples = [replace(SAMPLE, variant=variant) for variant in variants]
    samples.append(replace(SAMPLE, variant="naive_c"))

    def keys() -> dict[str, str]:
        current = replace(tool, digests=build.source_digests())
        return {
            artifact.path.name: artifact.key
            for artifact in build.plan_shape(current, samples, "time")
        }

    before = keys()
    for source in (
        "src/autotuner/tiling.py",
        "src/autotuner/skx_fsdbcst_nano_kernel.py",
        "src/autotuner/universe.py",
        "src/autotuner/merge_transform.awk",
        "src/eval/build.py",
        "src/eval/datasets.py",
        "src/eval/machines.py",
        "uv.lock",
        "xdsl/lowering.py",
        "xtc/lowering.py",
    ):
        path = Path(source)
        original = path.read_text()
        path.write_text(original + "\n# changed implementation\n")
        after = keys()
        affected = ("libxtcmm",) if source.startswith("xtc/") else variants
        expected = {
            f"{variant}.f64.{extension}"
            for variant in affected
            for extension in ("S", "time.o")
        }
        assert {name for name in before if before[name] != after[name]} == expected
        path.write_text(original)
    assert keys() == before

    # New files are dependencies without registering them in a source list.
    expected = {
        f"{variant}.f64.{extension}"
        for variant in variants
        for extension in ("S", "time.o")
    }
    for suffix in ("py", "awk"):
        path = Path(f"src/autotuner/new_helpers/nested/helper.{suffix}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# newly added source\n")
        after = keys()
        assert {name for name in before if before[name] != after[name]} == expected
        path.unlink()
        assert keys() == before

    # Plotting, measurement, import caches and unrelated packages do not rebuild.
    for source in (
        "src/plotting/plot_style.py",
        "src/eval/evaluate.py",
        "src/eval/validate.py",
    ):
        path = Path(source)
        original = path.read_text()
        path.write_text(original + "\n# changed implementation\n")
        assert keys() == before
        path.write_text(original)

    for spelling in (
        "src/autotuner/new_helpers/__pycache__/helper.py",
        "src/autotuner/new_helpers/helper.pyc",
        "src/plotting/new_plot.py",
        "src/other_package/helper.py",
    ):
        path = Path(spelling)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("not a build dependency\n")
    assert keys() == before


def test_the_builder_writes_where_the_datasets_say_it_should() -> None:
    # evaluate and the Snakefile both read paths off `datasets`; if the builder
    # ever spelled them differently, measurements would look for missing files.
    tool = build.toolchain("rapper")
    asm = build.asm_artifact(tool, SAMPLE)
    binary = build.binary_artifact(
        tool,
        SAMPLE,
        asm,
        build.driver_artifact(tool, SAMPLE, "time"),
        "time",
    )

    assert str(binary.path) == SAMPLE.path("rapper", "time.o")
    assert str(asm.path) == machine_file(
        "S",
        machine="rapper",
        kernel=SAMPLE.kernel,
        m=3,
        n=5,
        k=7,
        variant="compxsmm",
        dtype="f64",
    )


def test_one_shape_compiles_the_harness_once(tool: build.Toolchain) -> None:
    # The harness object depends on the shape and the dtype, never the variant,
    # which is what made the per-variant compile redundant under Snakemake.
    variants = ("libxsmm", "aocl", "compxsmm")
    plan = build.plan_shape(
        tool, [MatmulSample(3, 5, 7, v, "f64") for v in variants], "time"
    )

    drivers = [a for a in plan if a.path.name == "time.f64.o"]
    binaries = [a for a in plan if a.path.name.endswith(".time.o") and a not in drivers]

    assert len(drivers) == 1
    assert len(binaries) == len(variants)
    # Every binary links against that one object.
    assert all(drivers[0].path in b.needs for b in binaries)


@pytest.mark.parametrize("machine", ["tower", "ci", "neon"])
@pytest.mark.parametrize("package_available", [True, False])
def test_papi_headers_and_libraries_follow_the_machine_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    package_available: bool,
) -> None:
    # A non-default installation needs both flags; bare -lpapi can pick up a
    # different system version. Its presence must not enable PAPI on CI/macOS.
    include = f"-I{tmp_path}/papi/include"
    library = f"-L{tmp_path}/papi/lib"
    monkeypatch.setattr(
        build,
        "pkg_config",
        lambda module: ((include,), (library, "-lpapi"))
        if module == "papi" and package_available
        else ((), ()),
    )
    tool = build.toolchain(machine, root=tmp_path)
    driver, _, binary = build.plan_shape(
        tool, [MatmulSample(3, 5, 7, "naive_c", "f64")], "time"
    )
    compile_args = driver.steps[0].args
    link_args = binary.steps[0].args

    enabled = machine == "tower"
    assert (include in compile_args) == (enabled and package_available)
    assert (library in link_args) == (enabled and package_available)
    # Without a .pc file, PAPI-enabled profiles still use the default search
    # paths rather than silently switching to a different timer.
    assert ("-DUSE_PAPI" in compile_args) == enabled
    assert ("-lpapi" in link_args) == enabled


def test_a_binary_is_stale_when_its_assembly_recipe_changes(
    tool: build.Toolchain,
) -> None:
    obj = build.driver_artifact(tool, SAMPLE, "time")
    asm = build.asm_artifact(tool, SAMPLE)
    other = build.Artifact(asm.path, asm.steps, inputs=("a different generator",))

    before = build.binary_artifact(tool, SAMPLE, asm, obj, "time")
    after = build.binary_artifact(tool, SAMPLE, other, obj, "time")

    assert before.key != after.key


def test_a_recipe_key_follows_the_commands(tool: build.Toolchain) -> None:
    asm = build.asm_artifact(tool, SAMPLE)
    tweaked = build.Artifact(asm.path, (build.Step("run", ("clang", "-O2")),))

    assert asm.key != tweaked.key
    assert asm.key == build.Artifact(asm.path, asm.steps, asm.inputs).key


def test_expansion_rule_changes_invalidate_generated_code(build_repo: Path) -> None:
    rules = build_repo / "src/autotuner/schedules.py"
    rules.write_text("first expansion")
    before = build.source_digests(build_repo)
    rules.write_text("different expansion")
    after = build.source_digests(build_repo)
    assert before["xdsl"] != after["xdsl"]


def test_only_a_matching_key_on_an_existing_file_is_up_to_date(
    tmp_path: Path,
) -> None:
    artifact = build.Artifact(tmp_path / "out.S", (build.Step("run", ("true",)),))

    assert build.stale(artifact, {}, force=False)

    artifact.path.write_text("built")
    assert build.stale(artifact, {}, force=False)
    assert not build.stale(artifact, {str(artifact.path): artifact.key}, force=False)
    assert build.stale(artifact, {str(artifact.path): "something else"}, force=False)
    assert build.stale(artifact, {str(artifact.path): artifact.key}, force=True)


def test_an_identical_rebuild_leaves_the_old_binary_alone(tmp_path: Path) -> None:
    # `evaluate` re-measures any binary newer than its recorded time, and
    # measuring is the slow half of a dataset run.
    binary = tmp_path / "libxsmm.f64.time.o"
    binary.write_bytes(b"ELF")
    os.utime(binary, (10**9, 10**9))
    artifact = build.Artifact(binary, (), preserve=True)
    artifact.target.write_bytes(b"ELF")

    assert build.settle(artifact) is False
    assert binary.stat().st_mtime == 10**9
    assert not artifact.target.exists()


def test_a_changed_rebuild_replaces_the_binary(tmp_path: Path) -> None:
    binary = tmp_path / "libxsmm.f64.time.o"
    binary.write_bytes(b"ELF")
    artifact = build.Artifact(binary, (), preserve=True)
    artifact.target.write_bytes(b"ELF, but different")

    assert build.settle(artifact) is True
    assert binary.read_bytes() == b"ELF, but different"


def test_samples_of_one_shape_share_a_task() -> None:
    samples = [
        MatmulSample(1, 2, 3, "libxsmm", "f64"),
        MatmulSample(1, 2, 3, "aocl", "f64"),
        MatmulSample(1, 2, 3, "aocl", "f32"),
        ExpSample(128, 3, "libxsmm", "f32"),
        ExpSample(128, 3, "other", "f32"),
        ExpSample(128, 5, "libxsmm", "f32"),
        ExpSample(256, 3, "libxsmm", "f32"),
    ]

    assert list(build.by_shape(samples).values()) == [
        samples[:2],
        samples[2:3],
        samples[3:5],
        samples[5:6],
        samples[6:7],
    ]


def test_a_generated_file_is_cleared_before_it_is_written(
    tmp_path: Path,
) -> None:
    # The XSMM generators append, so a file left by an interrupted run would
    # otherwise end up with two kernels in it.
    generated = tmp_path / "libxsmm.f64.c"
    generated.write_text("stale\n")

    build.run_step(build.Step("remove", (str(generated),)))

    assert not generated.exists()


def test_a_step_environment_is_put_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XTC_MLIR_PREFIX", "before")

    with build.environment({"XTC_MLIR_PREFIX": "during"}):
        assert os.environ["XTC_MLIR_PREFIX"] == "during"

    assert os.environ["XTC_MLIR_PREFIX"] == "before"


def test_a_failing_step_is_reported_against_its_artifact(tmp_path: Path) -> None:
    job = build.ShapeJob(
        "1x1x1",
        (build.Artifact(tmp_path / "boom.S", (build.Step("run", ("false",)),)),),
    )

    result = build.build_shape(job)

    assert result.built == ()
    assert len(result.failures) == 1
    assert "false" in result.failures[0][1]


def test_a_failure_skips_what_depended_on_it(tmp_path: Path) -> None:
    asm = build.Artifact(tmp_path / "boom.S", (build.Step("run", ("false",)),))
    binary = build.Artifact(
        tmp_path / "boom.time.o",
        (build.Step("run", ("true",)),),
        needs=(asm.path,),
    )

    result = build.build_shape(build.ShapeJob("1x1x1", (asm, binary)))

    # One failure, and the link that could not have worked was never attempted.
    assert [path for path, _ in result.failures] == [str(asm.path)]
    assert result.built == ()


def test_an_unknown_variant_has_no_recipe(tool: build.Toolchain) -> None:
    with pytest.raises(build.BuildFailed, match="no recipe"):
        build.asm_artifact(tool, MatmulSample(1, 1, 1, "tvm", "f64"))


@pytest.mark.skipif(shutil.which("clang") is None, reason="needs a C compiler")
def test_a_kernel_builds_and_then_stays_built(tmp_path: Path) -> None:
    sample = MatmulSample(4, 4, 4, "naive_c", "f32")
    system_and_arch = (platform.system(), platform.machine())
    machine = {
        ("Darwin", "arm64"): "neon",
        ("Linux", "x86_64"): "ci",
    }.get(system_and_arch)
    if machine is None:
        pytest.skip(f"no machine configuration for {system_and_arch}")

    build.build([sample], machine, root=tmp_path, jobs=2, quiet=True)

    binary = tmp_path / Path(sample.path(machine, "time.o")).relative_to("build")
    assert binary.exists()
    stamped = binary.stat().st_mtime_ns

    # A second run has nothing to do, and above all does not disturb the binary.
    build.build([sample], machine, root=tmp_path, jobs=2, quiet=True)
    assert binary.stat().st_mtime_ns == stamped


@pytest.mark.skipif(shutil.which("clang") is None, reason="needs a C compiler")
@pytest.mark.parametrize("builder", ["python", "snakemake"])
def test_header_and_driver_changes_rebuild_the_kernel(
    build_repo: Path, builder: str
) -> None:
    machine = {
        ("Darwin", "arm64"): "neon",
        ("Linux", "x86_64"): "ci",
    }.get((platform.system(), platform.machine()))
    if machine is None:
        pytest.skip("no machine configuration for this host")
    sample = MatmulSample(3, 5, 7, "naive_c", "f32")
    binary = Path(sample.path(machine, "test.o"))
    asm = Path(sample.path(machine, "S"))

    def rebuild() -> None:
        if builder == "python":
            build.build([sample], machine, driver="test", jobs=1, quiet=True)
        else:
            subprocess.run(
                [sys.executable, "-m", "snakemake", "--cores", "1", str(binary)],
                capture_output=True,
                text=True,
                check=True,
            )

    rebuild()
    original_asm = asm.read_bytes()
    original_mtime = binary.stat().st_mtime_ns
    rebuild()
    assert binary.stat().st_mtime_ns == original_mtime

    # Both the harness and kernel include mnk.h. Rebuilding only the harness
    # leaves assembly with the old dimensions and breaks correctness.
    header = Path("headers/mnk.h")
    header.write_text(header.read_text().replace("M = CROWS", "M = CROWS - 1"))
    rebuild()
    assert asm.read_bytes() != original_asm
    done = subprocess.run([binary], capture_output=True, text=True, check=True)
    assert "Test Passed" in done.stdout

    driver = Path("kernels/matmul_colmaj/test.c")
    driver.write_text(
        driver.read_text().replace("Test Passed", "Updated driver passed")
    )
    rebuild()
    done = subprocess.run([binary], capture_output=True, text=True, check=True)
    assert "Updated driver passed" in done.stdout


@pytest.mark.skipif(
    (platform.system(), platform.machine()) != ("Darwin", "arm64"),
    reason="native M4 toolchain needs the Apple SDK",
)
@pytest.mark.parametrize("dtype", ["f32", "f64"])
def test_m4_native_correctness_driver(tmp_path: Path, dtype: str) -> None:
    sample = MatmulSample(5, 6, 7, "naive_c", dtype)
    build.build([sample], "m4", root=tmp_path, driver="test", jobs=1, quiet=True)
    binary = tmp_path / Path(sample.path("m4", "test.o")).relative_to("build")
    done = subprocess.run([binary], capture_output=True, text=True, check=True)
    assert "Test Passed" in done.stdout


def test_exp_builds_validates_and_matches_native_libxsmm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if (
        platform.system() != "Linux"
        or platform.machine() != "x86_64"
        or "avx512f" not in Path("/proc/cpuinfo").read_text()
        or not shutil.which("clang")
        or not build.pkg_config("libxsmm")[0]
    ):
        pytest.skip("requires AVX-512 and the LIBXSMM development package")
    # Correctness does not need tower's PAPI timer or its Zen 5 compiler target.
    monkeypatch.setitem(
        build.MACHINES,
        "ci",
        replace(build.MACHINES["ci"], libxsmm_arch="skx", isa="avx512"),
    )
    samples = [
        ExpSample(length, degree, variant, "f32")
        for degree in (3, 5)
        # No loop, full unroll, reduced unroll, two M regions, repeated unroll.
        for length in (16, 256, 272, 528, 1024)
        for variant in (
            "libxsmm",
            "xdsl_libxsmm",
            "compxsmm_manual",
            "compxsmm",
            "compxsmm_estrin",
        )
        if degree == 5 or variant != "compxsmm_estrin"
    ]
    # Build together to catch shared paths or a driver compiled for the wrong
    # degree, as well as an ambient hint overriding the requested polynomial.
    build.build(samples, "ci", root=tmp_path, driver="test", jobs=1, quiet=True)
    for sample in samples:
        binary = tmp_path / Path(sample.path("ci", "test.o")).relative_to("build")
        outputs = []
        for hint in ("0", "1"):
            done = subprocess.run(
                [binary],
                env=os.environ
                | {"LIBXSMM_X86_HINT_USE_HIGH_PREC_ELTWISE_APPROX": hint},
                capture_output=True,
                text=True,
                check=True,
            )
            assert f"Test Passed: degree-{sample.degree} exp" in done.stdout
            outputs.append(done.stdout)
        assert outputs[0] == outputs[1]
        relative_error = float(outputs[0].splitlines()[0].split(": ")[1])
        if sample.degree == 3:
            # The loose cubic tolerance alone would also accept degree five.
            assert 1e-5 < relative_error < 1e-3
        else:
            assert relative_error < 1e-6

        if sample.variant != "libxsmm":
            # The tolerance check above would miss swapped blend operands on
            # underflow lanes. Compare generated kernels against the real JIT
            # on mixed lanes, including both sides of its clamp boundaries.
            asm = binary.parent / f"{sample.variant}.f32.S"
            oracle = binary.parent / "compare"
            symbol = (
                "exp_kernel"
                if sample.variant == "xdsl_libxsmm"
                else f"{sample.variant}_exp_kernel"
            )
            cflags, libs = build.pkg_config("libxsmm")
            subprocess.run(
                [
                    "clang",
                    "-O2",
                    *cflags,
                    f"-DLENGTH={sample.length}",
                    f"-DEXP_DEGREE={sample.degree}",
                    f"-DEXP_ESTRIN={int(sample.variant == 'compxsmm_estrin')}",
                    f"-Dexp_kernel={symbol}",
                    "tests/libxsmm/exp_compare.c",
                    str(asm),
                    *libs,
                    "-lm",
                    "-o",
                    str(oracle),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            result = subprocess.run(
                [oracle], capture_output=True, text=True, check=True
            )
            assert (
                "Estrin matches native exp profile"
                if sample.variant == "compxsmm_estrin"
                else "Native and generated exp agree"
            ) in result.stdout

    # Exercise the real paired timer too: relocation must preserve outputs and
    # guards for both a straight-line kernel and a looped kernel, in either order.
    timed = [s for s in samples if s.length in (16, 1024)]
    build.build(timed, "ci", root=tmp_path, jobs=1, quiet=True)
    for sample in timed:
        if sample.variant != "libxsmm":
            continue
        binary = (
            tmp_path / Path(sample.path("ci", "time.o")).relative_to("build")
        ).with_name("paired.f32.time.o")
        variants = ("libxsmm", "xdsl_libxsmm", "compxsmm_manual", "compxsmm")
        if sample.degree == 5:
            variants += ("compxsmm_estrin",)
        for order, args in ((0, ()), (1, ("--reverse",))):
            done = subprocess.run(
                [binary, *args], capture_output=True, text=True, check=True
            )
            rows = json.loads(done.stdout)
            assert [r["variant"] for r in rows] == list(variants[:: -1 if order else 1])
            assert all(r["measurement"] == "paired-fixed-v2" for r in rows)
            assert all(r["placement_offset"] == 0 and r["order"] == order for r in rows)
            # Exactly the same page-aligned entry address for every variant.
            assert len({r["code_address"] for r in rows}) == 1
            assert all(int(r["code_address"], 16) % 4096 == 0 for r in rows)
            assert all(math.isfinite(r["time"]) and r["time"] > 0 for r in rows)


@pytest.mark.parametrize("host", [("Linux", "aarch64"), ("Darwin", "x86_64")])
def test_m4_requires_native_apple_silicon(
    monkeypatch: pytest.MonkeyPatch, host: tuple[str, str]
) -> None:
    monkeypatch.setattr(platform, "system", lambda: host[0])
    monkeypatch.setattr(platform, "machine", lambda: host[1])
    with pytest.raises(build.BuildFailed, match="native Apple Silicon"):
        build.toolchain("m4")


def test_m4_does_not_use_the_legacy_cycle_estimate(tool: build.Toolchain) -> None:
    with pytest.raises(build.BuildFailed, match="timing is not enabled"):
        build.plan_shape(replace(tool, machine="m4"), [SAMPLE], "time")


@pytest.mark.skipif(shutil.which("clang") is None, reason="needs a C compiler")
def test_a_libxsmm_upgrade_through_a_symlink_rebuilds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = {
        ("Darwin", "arm64"): "neon",
        ("Linux", "x86_64"): "ci",
    }.get((platform.system(), platform.machine()))
    if machine is None:
        pytest.skip("no machine configuration for this host")

    # Docker keeps /opt/toolchain/bin fixed across image upgrades, but its
    # symlinks point into a different, immutable Nix package each time.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    generator = bin_dir / "libxsmm_gemm_generator"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    sample = MatmulSample(1, 1, 1, "libxsmm", "f32")
    root = tmp_path / "build"
    binary = tmp_path / sample.path(machine, "test.o")
    generated = binary.with_name("libxsmm.f32.c")
    executables: list[bytes] = []

    for increment in (1, 2):
        implementation = tmp_path / f"generator-{increment}"
        source = f"void matmul(float *A, float *B, float *C) {{ C[0] += {increment}; }}"
        implementation.write_text(f"#!/bin/sh\nprintf '%s\\n' '{source}' > \"$2\"\n")
        implementation.chmod(0o755)
        generator.unlink(missing_ok=True)
        generator.symlink_to(implementation)

        build.build([sample], machine, root=root, driver="test", jobs=1, quiet=True)
        assert generated.read_text().strip() == source
        executables.append(binary.read_bytes())
        stamped = binary.stat().st_mtime_ns
        build.build([sample], machine, root=root, driver="test", jobs=1, quiet=True)
        assert binary.stat().st_mtime_ns == stamped

    assert executables[0] != executables[1]


def test_only_the_manual_compxsmm_keeps_the_generators_registers(
    tool: build.Toolchain,
) -> None:
    # The shared CompXSMM IR leaves registers for xDSL to allocate, while the
    # manual variant keeps the generator's assignment.
    def generate_args(variant: str) -> tuple[str, ...]:
        sample = MatmulSample(3, 5, 7, variant, "f64")
        (step,) = [
            s
            for s in build.asm_artifact(tool, sample).steps
            if s.kind == "generate:compxsmm"
        ]
        return step.args

    assert "--disable-regalloc" in generate_args("compxsmm")
    assert "--disable-regalloc" not in generate_args("compxsmm_manual")


def test_compxsmm_schedules_use_the_same_generated_mlir(tool: build.Toolchain) -> None:
    variants = (
        "compxsmm",
        "compxsmm_plusnarrow",
        "compxsmm_llvm",
        "libxsmm-skx-fsdbcst",
        "libxsmm-skx-nofsdbcst",
    )
    mlirs = [
        next(
            step.args[1]
            for step in build.asm_artifact(
                tool, MatmulSample(3, 5, 7, variant, "f64")
            ).steps
            if step.kind == "generate:compxsmm"
        )
        for variant in variants
    ]

    assert len(set(mlirs)) == 1


def test_pinned_compxsmm_schedules_run_distinct_pipelines(
    tool: build.Toolchain,
) -> None:
    for variant in ("libxsmm-skx-fsdbcst", "libxsmm-skx-nofsdbcst"):
        assert f"strategy={variant}" in tool.pipelines[variant]
        assert "{nanokernel}" not in tool.pipelines[variant]
        assert "disable-loop-construction=true" in tool.pipelines[variant]
        assert "x86-allocate-registers" in tool.pipelines[variant]


def test_the_two_compxsmm_variants_run_different_pipelines(
    tool: build.Toolchain,
) -> None:
    allocated = tool.pipelines["compxsmm"]
    manual = tool.pipelines["compxsmm_manual"]

    assert "x86-allocate-registers" in allocated
    assert "x86-allocate-registers" not in manual
    assert manual
