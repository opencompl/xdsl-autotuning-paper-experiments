# xdsl-autotuning-paper-experiments

This repository contains code to generate data and graphs for the xDSL Autotuning paper
(title TBD).

The objective is for the code to be easy to adapt and extend, and to be able to run on
four platforms:

1. macOS on ARM
2. Intel native
3. GitHub CI
4. Docker

Each of these has quirks and limitations.

`uiCA` can only be installed on x86 devices, and has a weird installation process, so
it's only installed exercised in the Docker container.
Running Docker on ARM macs lets us execute x86 code, but we have not set up ARM
simulation to test the ARM code on x86 devices.

## Setting Up

There are two kinds of actions to perform in this repository: running tests (to quickly
check that the code in this repo is correct), and compute the data and charts for the
paper.

### Machines, models, and ISAs

The configuration keeps four related concepts separate:

- **Machine:** a named execution environment, such as `tower`, `pinocchio`, or
  `rapper`. This selects measurement settings and names output directories.
- **Family:** the processor family in that machine, such as `zen5` or
  `cascadelake`.
- **ISA:** the instructions that generated code may use, such as `avx512` or
  `neon`.
- **Compiler configuration:** the compiler's target triple, `-march`, and
  `-mtune` values. These use compiler-specific spellings such as `znver5`.

The libxsmm generator deliberately retains libxsmm's own `arch` terminology and
codes such as `skx` and `clx`. A non-Intel machine may therefore have
`isa: avx512` and `libxsmm_arch: skx`: the latter is passed to libxsmm and does
not claim that the physical CPU is Skylake. The CompXSMM reimplementation uses
a separate `strategy` option, currently `libxsmm-skx`, to select the scheduling
and nano-kernel policy reproduced from libxsmm. This makes room for future
non-libxsmm strategies without confusing a policy with the machine's ISA.
Likewise, the llvm-mca analyzer exposes `arch` and `cpu`, matching llvm-mca's
`-march` and `-mcpu` options; those names are local to that tool boundary.

### Matrix layout

Every kernel is column-major, the layout libxsmm and the BLAS baselines use, so
a shape `MxNxK` names one GEMM for all of them: `A` is `M*K` with leading
dimension `M`, `B` is `K*N` with leading dimension `K`, and `C` is `M*N` with
leading dimension `M`. `M` is therefore the contiguous dimension -- the one a
nano-kernel vectorizes -- and `N` the one it blocks into columns. Every
generator is handed `m n k lda ldb ldc` as `M N K M K M` and emits
`void matmul(A, B, C)` directly, so nothing is transposed or wrapped on the way
into the timing and validation drivers. Kernel sources live in
`kernels/matmul_colmaj/`.

### Setting up a new machine

When running on a new machine, please create a `.env` file with the format:

```sh
MACHINE=your_machine_name_here
# Optional. Omit to use Snakemake's default ILP scheduler.
# On Apple Silicon, set greedy — PuLP's bundled CBC is x86_64-only.
# SNAKEMAKE_SCHEDULER=greedy
```

Then add the machine to
[`src/eval/machines.py`](src/eval/machines.py). Specify its family,
ISA, compiler settings, and—when libxsmm variants are supported—the
corresponding `libxsmm_arch`. Finally, populate `TESTSET` and
`DATASET_VARIANTS` in the Snakefile.

`neon` is retained as the historical machine identifier for the Apple M2 Max;
its `isa` field, rather than its name, is the authoritative ISA metadata. `ci`
is a synthetic generic x86-64 machine profile.

### Running Tests

We use two kinds of tests in this repository:

1. lit/filecheck
2. snakemake tests

Running `make tests` executes both of them, installing dependencies if necessary.
These should be able to run on the host computer, or on the Docker container.
In order to execute them in the Docker container, first run `make docker-run`, then
`make tests`.
The two test CI jobs test each of these flows, but we don't have an ARM CI so one tests
the Docker container, and the other host linux x86 execution, so please be mindful when
pushing things that affect ARM code, as these may have to be tested locally.

Running `make tests` will automatically detect the platform, and run only the tests that
can be executed on that machine.
For example, when executing `make tests` on macOS, x86 assembly will be created, but it
will not be executed.

### Computing Data

Generate data for the selected machine by running `make dataset`. JSONL outputs
are written under `data/<MACHINE>/` (with `MACHINE` from `.env` or the `machine`
setting in `default.yaml`); filenames use `<dtype>.<dataset>.jsonl` (for example
`f32.ttile.jsonl`). Build artifacts go under `build/<MACHINE>/`. Each new result
records its machine, family, ISA, compiler `march`, and libxsmm architecture.

[T-tile chart generation.](https://gitlab.inria.fr/ntollena/ics-experiments/-/tree/main/paper_versions/asplos/small_mm_figure_Gui?ref_type=heads)

### Imported matmul figures

The f32/f64 square sweeps and f64 nano-kernel grids for `rapper`, `chartreuse7`,
and `larochette` under `data/matmul-paper/` are copied unchanged from
[`jm/plots-and-grid5000` at b20bd16](https://github.com/opencompl/xdsl-autotuning-paper-experiments/commit/b20bd16006d4154af3e7eafab6caf203512c962e).
That revision identifies the source snapshot, not a claim that every dataset
was measured at that revision. Its Git history records the individual runs.
These are experimental results: this checkout can render them, but its matmul
generator does not yet reproduce the new Zen 4 and narrow-tail kernels.
Grid'5000 tooling and the experimental exp code, data, and plots are not imported.

Run `make plots` to render the available figures without running benchmarks.
The squares, baselines, and grid targets prefer `data/matmul-paper/<machine>/`
when present, falling back to `data/<machine>/` for other machines. The original
benchmark datasets and `make dataset` remain unchanged; benchmark reruns cannot
overwrite the paper snapshot. The exploratory small-matrix plots still use the
original datasets, not the imported square sweeps.
The combined squares/baselines figure is four PDFs plus a shared legend:

```sh
make plots/f32.squares_baselines.rapper.pdf plots/f64.squares_baselines.rapper.pdf \
     plots/f32.squares_baselines.chartreuse7.pdf plots/f64.squares_baselines.chartreuse7.pdf \
     plots/squares_baselines.legend.pdf
make plots/f64.nanokernel_grid.rapper.pdf plots/f64.nanokernel_grid.chartreuse7.pdf
```

Arrange Rapper left, Chartreuse7 right, f32 above f64, and the legend below.
Include panels at their natural size, not equal outer widths: hidden axis labels
reduce the margins while keeping the axes the same size. For a standalone panel,
`uv run plot-squares-baselines data/matmul-paper/chartreuse7/f64.squares.jsonl --output panel.pdf`
keeps both axes. Labels use the dataset's recorded family, so rendering does not
require configuring that machine for evaluation.

The grids draw known variants present in each dataset, in a fixed legend order.
They default to M <= 12; `plot-grid --max-m 32` restores the full measured sweep.
Rapper and Chartreuse7 have sibling `f64.nanokernel_grid.plot.json` files recording
the source revision, the dataset's SHA-256, and the selected variant for every M.
Those selections were evaluated with the source snapshot's f64 AVX-512
`SkxPlusNarrowNanoKernel` heuristic. The highlight follows the selected kernel's
pinned measurements; it is not another measured curve. Plotting never imports or
executes the current generator's heuristic.

Older grids, including Tower and Larochette, have no selection snapshot and draw
only their measured curves, without a selection highlight or its legend entry.
If measurements change, a stale selection snapshot is rejected rather than
silently applied. Remove it to plot measurements alone, or regenerate it with
the matching experiment's heuristic and record the new hash and source revision.
To plot a fresh benchmark rather than the paper snapshot, pass its
`data/<machine>/...jsonl` path directly to the plot command. The current generator
cannot regenerate the imported experiments.

### Initial FP32 exp experiment

`f32.exp` currently runs on `tower` and measures native LIBXSMM's degree-three
and degree-five approximations at lengths 16, 32, 64, 128, 256, 512, and 1024.
Every shape is a packed column vector: `M=length`, `N=1`, `ldi=ldo=length`.
The experiment deliberately excludes partial vectors, strided matrices, and
streaming-sized buffers.

In the Nix development shell (`nix develop`), run:

```sh
uv run validate-dataset --machine tower f32.exp
taskset -c 2 uv run evaluate --machine tower f32.exp
make plots/f32.exp.tower.pdf plots/tower/f32.exp.png
```

The same Python builder and evaluator used for matmul write artifacts under
`build/tower/exp/degree<3|5>/<length>/` and three measurement passes to
`data/tower/f32.exp.jsonl` (42 rows). Each degree has separate binaries, timing
caches, and process-local JIT dispatch. The plot shows one column per degree
on shared cycles-per-element axes, taking each length's minimum of three runs
with the same `best_of_repeats` helper as matmul. There is no speedup panel.
`make plots` includes exp wherever its data exists; it never launches
measurements. To remeasure this experiment, remove only
`build/tower/exp/degree*/*/libxsmm.f32.time*.txt` before rerunning `evaluate`.

LIBXSMM dispatch runs once before warmup, with the machine's explicit `skx`
target. `LIBXSMM_X86_HINT_USE_HIGH_PREC_ELTWISE_APPROX` is forced to `0` for
degree three and `1` for degree five, independently of the ambient environment.
Reference fallbacks are rejected. `exp_init()` returns the native unary
function pointer; the timed loop calls it with a prefilled
`libxsmm_meltw_unary_param`. Input and output are separate, 64-byte-aligned,
cache-resident arrays. Initialization, 1,000 warmup calls, and the final output
checksum are outside timing. The timing loop processes 268,435,456 elements
per pass, using tower's PAPI cycle counter. This native-only experiment calls
the JIT kernel directly, without code relocation or placement comparisons.
It uses the same LIBXSMM revision pinned in `flake.nix` as current matmul builds.

Inputs are deterministic fractional FP32 values in `[-10,10)` with seed 42.
Validation also uses seed 43, compares against double-precision `exp` with a
maximum relative error of `1e-3` for degree three and `1e-6` for degree five,
and rejects nonfinite outputs, input writes, and writes to output guards.
These are finite-domain contracts, not claims of correctly rounded `expf` or
identical behavior for subnormal results outside the tested input range.
The literal xDSL port and CompXSMM are not yet included.

### AOCL-BLAS baseline

On x86-64 Linux, the Nix toolchain builds the single-threaded CBLAS interface from
AMD AOCL-BLAS 5.3.2. It uses the `amdzen` configuration so the same package contains
the Zen 4 and Zen 5 AVX-512 kernels and selects the appropriate implementation at
runtime. The Docker image receives the same package through the copied Nix closure.

The `aocl` benchmark variant is enabled for the `tower`, `rapper`, and `pinocchio`
targets. Before collecting data on a new machine, verify the package and the selected
runtime code path:

```sh
pkg-config --modversion blis
BLIS_ARCH_DEBUG=1 uv run snakemake --cores 1 --forceall \
  build/tower/matmul_colmaj/16x3x5/aocl.f64.test.log \
  --config machine=tower
```

The debug run should report an architecture-specific path rather than `generic`.
Do not set `BLIS_ARCH_TYPE` for measured runs: it overrides AOCL's safety checks and
can force unsupported instructions. Measurements set both `OMP_NUM_THREADS=1` and
`BLIS_NUM_THREADS=1`; the packaged library itself is also built without threading.

Once this smoke test passes, `make dataset_validate MACHINE=tower` validates the full
tower dataset and `make dataset MACHINE=tower` collects its measurements.

### Plotting

Plot data using `make plots`; this command fails when required input data is
missing rather than starting measurements. PNGs are written under
`plots/<machine>/` for each machine with JSONL inputs (for example `neon`,
`tower`, or `pinocchio`). Plotting does not depend on the currently selected
`MACHINE`. Plot titles resolve each machine's `display_name` from
`src/eval/machines.py`; result files must use the current `machine` field
rather than the legacy `target` field.

### Matrix-multiplication summary statistics

Generate `data/matmul-statistics.jsonl` for every machine with square-matmul
measurements in `data/`, without building or running benchmarks:

```sh
make matmul-statistics
```

The target reads `data/*/*.squares.jsonl`, independently of the selected `MACHINE`.
It writes one JSONL record per machine, datatype, and implementation, containing
only `machine`, `dtype`, `variant`, `best_observed_percent`, and
`best_baseline_percent`. FP32 and FP64 are separate, with no pooled rows. Each
case has equal weight after taking its fastest repeat. Percentages are rounded
to two decimal places only when writing the file. The script assumes complete,
valid measurements for each machine.

To select particular datasets or an output location, invoke the script directly:

```sh
uv run matmul-statistics data/rapper/f32.squares.jsonl data/rapper/f64.squares.jsonl \
  --output matmul-statistics.jsonl
```

- `best_observed_percent`: 100 times the geometric mean of best time / implementation
  time, where the best is taken across **all supplied implementations at each case**.
  A score of 100 means fastest or tied on every case, not 100% of hardware peak.
- `best_baseline_percent`: the same calculation, but the best time is chosen from
  only `libxsmm`, `libxtcmm` (XTC), `mkl`, and `aocl` **at each case**. The winning
  baseline can change between cases; this does not choose one baseline for the
  whole sweep or average comparisons against individual baselines. A score of
  105 means 1.05x the per-case best baseline's throughput in geometric mean.
  Unlike the all-implementations score, this score can exceed 100.

## Building The Docker Container

Run `make docker-build`.

We have a CI script that publishes a new version of Docker automatically when a commit
in `main` is tagged with a tag like `v1.2.3`.
So far we've used 0ver (just incrementing the minor version, `v0.1.0`, `v0.2.0`, etc.).
After publishing a new image, bump the `container:` image tag in
[`.github/workflows/ci-docker.yml`](.github/workflows/ci-docker.yml) so the Docker CI job uses it.

### Virtual Environments

The aim is for this project to run both natively on the host and in Docker.

- **Host:** use `uv sync` (or `make` targets that rely on `uv run`) as usual; the project lives in a local `.venv` (default for uv).
- **Docker:** the image defines a single environment at `/opt/venv` via `UV_PROJECT_ENVIRONMENT` and `PATH`. The image is built with `pyproject.toml` and `uv.lock` (`uv sync --locked --no-install-project`). The [`docker/entrypoint.sh`](docker/entrypoint.sh) runs `uv sync --directory /src --locked --inexact` when the container starts so the mounted repository is installed in editable form and stays in sync with the lockfile. The `--inexact` flag keeps extra packages installed only in the image (for example uiCA) from being removed.

When you change the image or dependencies, rebuild the image (`make docker-build`) or pull a published CI image; you do not need a separate `venv_docker` directory on the host.

## Configuring Machines

### Disabling Frequency Switching

It's important for the cores to have predictable frequencies for a given machine.

On the tower (ASUS BIOS, AMD Ryzen 9 9950X):

- reboot computer and press del to go into BIOS
- Ai Tweaker
  - CPU Core Performance Boost → Disabled — prevents turbo frequencies that vary
    with thermal/power conditions
  - Ai Overclock Tuner → Manual — gives explicit control over clock settings
    instead of letting the board auto-adjust
  - Precision Boost Overdrive (PBO) → Disabled — prevents opportunistic boosting
    beyond stock limits based on thermal/power headroom
  - ASUS Performance Enhancement / MultiCore Enhancement → Disabled — prevents
    ASUS firmware from overriding AMD's default power limits
- Advanced → AMD CBS
  - Global C-state Control → Disabled — prevents cores from entering low-power
    sleep states, which cause variable wake-up latency
  - CPU Common Options
    - Power Supply Idle Control → Typical Current Idle — prevents the package
      from entering deep idle states that cause latency spikes on wake
  - DF Common Options
    - DF (Data Fabric) C-states → Disabled — prevents the Infinity Fabric
      (interconnect between CCDs) from entering idle states, which adds
      latency to cross-CCD memory accesses
  <!-- - CPPC → Disabled — disables AMD's per-core performance hinting to
    firmware, removing a source of asymmetric core behavior -->
  <!-- - CPPC Preferred Cores → Disabled — prevents the firmware from ranking
    cores by silicon quality and steering work to "preferred" cores -->
  <!-- - SMT → consider disabling if only benchmarking on physical cores —
    SMT causes shared execution resources (L1, ALUs) to contend -->
<!-- - Advanced → AMD CBS → NBIO
  - IOMMU → Disabled — removes DMA remapping overhead (only needed for
    virtualization/passthrough) -->

#### Kernel boot parameters

Add to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then run
`sudo update-grub` and reboot:

```text
isolcpus=2-15 nohz_full=2-15 rcu_nocbs=2-15
```

- `isolcpus=2-15` — removes cores 2-15 from the general scheduler so only
  explicitly pinned tasks run there (leaves cores 0-1 for the OS)
- `nohz_full=2-15` — disables the periodic timer tick on isolated cores,
  eliminating a source of regular interrupts
- `rcu_nocbs=2-15` — offloads RCU callbacks away from isolated cores,
  preventing kernel bookkeeping from interrupting benchmarks

#### Runtime setup (run before benchmarking)

```sh
# 0. Disable simultaneous multithreading (offline sibling hardware threads)
echo off | sudo tee /sys/devices/system/cpu/smt/control

# verify — should print 0
cat /sys/devices/system/cpu/smt/active

# 1. Switch amd-pstate from EPP to passive mode (hands control to cpufreq)
echo passive | sudo tee /sys/devices/system/cpu/amd_pstate/status

# 2. Set performance governor on all cores
sudo cpupower frequency-set -g performance

# 3. Disable boost (prevents unsustainable frequency spikes)
echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost

# 4. Pin all cores to base clock (4.3 GHz = sustained, below thermal throttle)
sudo cpupower frequency-set -f 4300000

# 5. Stop thermald if running (it will fight the above settings)
sudo systemctl stop thermald

# 6. Disable NMI watchdog (generates periodic interrupts on every core)
echo 0 | sudo tee /proc/sys/kernel/nmi_watchdog

# 7. Disable Transparent Huge Pages (THP compaction causes latency spikes)
echo never | sudo tee /sys/kernel/mm/transparent_hugepage/enabled

# 8. Disable ASLR (address randomization causes layout-dependent variance)
echo 0 | sudo tee /proc/sys/kernel/randomize_va_space

# 9. Allow access to hardware counters for PAPI/perf.
# This is a host kernel setting, so it also affects runs inside Docker containers.
sudo sysctl -w kernel.perf_event_paranoid=-1

# 10. Move IRQs away from benchmark cores (pin all IRQs to cores 0-1)
for irq_dir in /proc/irq/*/; do
    echo 3 | sudo tee "$irq_dir/smp_affinity" 2>/dev/null || true
done

# 11. Stop unnecessary services that cause background activity
sudo systemctl stop unattended-upgrades snapd cron atd 2>/dev/null || true

# 12. Verify — all cores should show ~4300 MHz
cat /proc/cpuinfo | grep "cpu MHz"
```

### Integrate within the measurement harness

Every new machine requires an entry in `src/eval/machines.py`.

Fill in `family`, `isa`, `display_name`, `target_triple`, `march`, and `mtune`.
The compiler fields must be accepted by the selected compiler. Set
`libxsmm_arch` only when the machine can run the corresponding
libxsmm-generated instructions.

For a Linux computer, we offer the possibility to access hardware counters (which are more precise than the monotonic clock) through the PAPI library. It is necessary to first install PAPI (on Ubuntu: `sudo apt install papi-tools libpapi-dev`), then configure the system to grant access to the counters with `sudo sysctl -w kernel.perf_event_paranoid=-1`. Finally, verify that the `PAPI_TOT_CYC` event is available using the command `papi_avail`. If it is, add `papi` to the machine's `libs` in `src/eval/machines.py`. If this value is too restrictive on the host (for example `4`), PAPI-based timers can fail with errors like `Event does not exist`, including when running inside Docker.

To obtain the `freq` and `peak_f32` keys, use the information generated by this script: <https://gitlab.inria.fr/CORSE/perf-fma>

The `freq` key is provided directly, and the `peak_f32` key is calculated using the formula: `vector_size * n_fma * 2`
