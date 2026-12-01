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

There are two ways to describe the machine itself, and which one to use depends
on whether the machine is one the paper reports.

**Detected (any machine).** Ask the machine to describe itself:

```sh
uv run machine-profile --name your_machine_name_here
```

This writes `machines/<name>.json`, which the harness loads exactly as if the
machine had been written into `machines.py`, so `MACHINE=<name>` then works
everywhere — including the `DATASET_VARIANTS` fallback in the Snakefile, which
derives the variant list from what the hardware can actually run rather than
requiring an entry. Nothing is looked up in a table of CPUs: `march` is
whatever the compiler resolves `-march=native` to, `isa` follows from the CPU
flags, and whether hardware counters are used follows from a probe that runs
them. See [`machines/README.md`](machines/README.md), and note that `peak_f32`
is deliberately left for later — the plots simply show absolute throughput
until it is filled in.

This is the route for a machine you do not control, a Grid'5000 node above all:
`g5k-tools/.venv/bin/g5k-eval <node>` stages this checkout on the site, reserves
the node and runs the whole evaluation on it. See
[`g5k-tools/README.md`](g5k-tools/README.md).

**Written out (the machines the paper reports).** Add an entry to
`STATIC_MACHINES` in
[`src/autotuner/machines.py`](src/autotuner/machines.py) — family, ISA,
compiler settings, and, when libxsmm variants are supported, the corresponding
`libxsmm_arch` — and populate `TESTSET` and `DATASET_VARIANTS_BY_NAME` in the
Snakefile. These are frozen by hand so their published numbers stay
reproducible, and a detected profile is refused if it would shadow one.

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

### Initial FP32 exp experiment

`f32.exp` currently runs on `tower` and compares native LIBXSMM, its literal
Python/xDSL port (`xdsl_libxsmm`), manually allocated CompXSMM (`compxsmm_manual`,
"CompXSMM - RA" in the plot), and allocator-driven CompXSMM (`compxsmm`).
Both degree-three and degree-five approximations run at lengths
16, 32, 64, 128, 256, 512, and 1024.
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
`data/tower/f32.exp.jsonl` (168 rows). Each shape/degree has one
`paired.f32.time.o` containing all implementations. Each pass measures one batch
per implementation at offset zero in a page-aligned executable buffer. Variant
order is forward, reverse, then forward across the three whole-dataset sweeps.
All sides of each comparison therefore use exactly the same code address,
caller, input, and output buffers; the absolute address can vary between runs.
The JSONL retains every timing, placement, order, pass, and executable address,
tagged `paired-fixed-v2` to distinguish this protocol from older measurements.
Like matmul, the plot takes each implementation's minimum of the three runs,
using the shared `best_of_repeats` helper. Speedup is the ratio of those minima
at the **same degree**, never against a lower-accuracy approximation. Placement
is predetermined, not selected independently for each implementation.
Matched placement removes the JIT-versus-static address difference, not all
microarchitectural state or measurement variation. Identical-code controls still
vary in the smallest cases; these results establish approximate agreement, not
reliable sub-percent speed differences.
`make plots` includes exp wherever its data exists; it never launches
measurements. To remeasure this experiment, remove only
`build/tower/exp/degree*/*/paired.f32.time*.txt` before rerunning `evaluate`.
Old separate-executable and multi-placement measurements are rejected by the
exp plotter; they must be rerun, not relabelled.

Current matmul builds and exp builds share the `flake.nix` LIBXSMM pin
`3057b239c16994d307589e40e45f40857ad5f5b8`: matmul uses its standalone GEMM
generator, while exp uses its unary JIT API. The committed tower square-matmul
measurements predate that upgrade, when the pin was
`10b7dc82b3c46157e76eb40e4e959555f895b24d`. Their JSONL does not record the
library revision, so it cannot independently establish binary provenance.
Rerun those datasets before claiming a uniform-version matmul/exp comparison.

LIBXSMM dispatch runs once before warmup, with the machine's explicit `skx`
target. `LIBXSMM_X86_HINT_USE_HIGH_PREC_ELTWISE_APPROX` is forced to `0` for
degree three and `1` for degree five, independently of the ambient environment.
Reference fallbacks are rejected. All kernels use the same unary function-pointer
ABI; one non-inlined timed loop calls them with a prefilled
`libxsmm_meltw_unary_param`. Input and output are separate, 64-byte-aligned,
cache-resident arrays. Initialization, code copying, permission changes, 1,000
warmup calls, and output validation are outside timing. Each reading processes
268,435,456 elements using tower's PAPI cycle counter. The relocated output is
checked bit-for-bit against the original kernel, with input and output guards.
Code pages alternate between writable and executable, never both at once.

Inputs are deterministic fractional FP32 values in `[-10,10)` with seed 42.
Validation also uses seed 43 and adjacent FP32 inputs at range-reduction
boundaries, compares against double-precision `exp` with a
maximum relative error of `1e-3` for degree three and `1e-6` for degree five,
and rejects nonfinite outputs, input writes, and writes to output guards.
These are finite-domain contracts, not claims of correctly rounded `expf` or
identical behavior for subnormal results outside the tested input range.
All generated variants also have a native-JIT differential test with mixed underflow, overflow,
NaN, and infinity lanes, including lengths around unroll and region boundaries.

Generate assembly independently, as with `libxsmm-gemm`:

```sh
uv run libxsmm-exp /tmp/exp.mlir exp_kernel 256 --degree 5 --arch skx
uv run xdsl-opt /tmp/exp.mlir -p x86-prologue-epilogue-insertion -t x86-asm -o /tmp/exp.S
```

The entry point accepts packed full-vector FP32 columns on SKX and rejects
other shapes/targets. The port shares the existing `libxsmm_gemm` package's
instruction helpers and keeps upstream's separation of register setup,
M-region blocking, register-block load/compute/store, and per-vector polynomial
emission. It preserves coefficients, register assignments, the 16-vector unroll
cap, and the per-constant jump/inline-data/load startup sequence. Loop entry uses
SSA fallthrough, emitting no instruction, as in LIBXSMM and the matmul port.
Missing x86 ops live in this repository's
`autotuner.dialects.x86_ext`, without changing the xDSL pin.

CompXSMM emits `xsmm.exp`, then lowers it to the same blocking through
`x86_scf.for` loops and `xsmm.polynomial`. The polynomial contains an ordinary
array of scalar FP32 constants and read-only bindings to the existing
`xsmm.polynomial_constants` results. Local expansion chooses a recurrence;
`xsmm.horner` expands one fused step at a time. The manual and allocated Horner
versions differ only in register assignment. To emit either version's assembly:

```sh
# Manual assignment, matching LIBXSMM's registers.
uv run compxsmm-exp /tmp/exp.mlir exp_kernel 256 --degree 5
uv run xdsl-opt /tmp/exp.mlir \
  -p x86-regalloc-verify-liveness,xsmm-apply-exp-schedule,x86-regalloc-verify-liveness,xsmm-expand-polynomial,x86-regalloc-verify-liveness,xsmm-expand-horner,xsmm-expand-polynomial-constants,x86-regalloc-verify-liveness,convert-x86-scf-to-x86,x86-prologue-epilogue-insertion \
  -t x86-asm -o /tmp/exp-manual.S
# Leave all non-ABI registers unallocated, then run xDSL's allocator.
uv run compxsmm-exp /tmp/exp.mlir exp_kernel 256 --degree 5 --disable-regalloc
uv run xdsl-opt /tmp/exp.mlir \
  -p 'x86-regalloc-verify-liveness,xsmm-apply-exp-schedule{disable-regalloc=true},x86-regalloc-verify-liveness,xsmm-expand-polynomial,x86-regalloc-verify-liveness,xsmm-expand-horner,xsmm-expand-polynomial-constants,x86-regalloc-verify-liveness,x86-allocate-registers-with-masks,x86-regalloc-verify-liveness,convert-x86-scf-to-x86,x86-prologue-epilogue-insertion' \
  -t x86-asm -o /tmp/exp-allocated.S
```

For the fixed quintic Estrin schedule, replace `xsmm-expand-polynomial` in the
allocated pipeline with `xsmm-expand-polynomial{schedule=estrin5}`. Everything
else, including coefficients, range reduction and loop blocking, stays the same.
The expansion emits `r2 = r*r`, the pairs `q0 = fma(r,c1,c0)` and
`q1 = fma(r,c3,c2)`, then `s = fma(q1,r2,q0)`, `q2 = fma(r,c5,c4)`,
`r4 = r2*r2` and `p = fma(q2,r4,s)`. Delaying q2 and r4 limits overlapping
temporary lifetimes. The explicit `reassoc, contract` permissions allow this
different rounded evaluation tree; it retains the `1e-6` exp accuracy bound,
not bitwise equality with Horner. There is no schedule search.

The focused `f32.exp_schedules` dataset measures degree five at the same seven
lengths. Its plot shows native LIBXSMM, allocated CompXSMM/Horner and allocated
CompXSMM/Estrin; the literal port and manual Horner remain measured controls.
The quintic paired executable always includes all five implementations, so it
has one timing cache even when a dataset selects fewer curves. Degree three
retains four implementations. Both datasets use three passes at offset zero,
alternating execution order, with the same minimum-of-three aggregation.
`data/tower/f32.exp_schedules.jsonl` retains all 105 readings.

```sh
uv run validate-dataset --machine tower f32.exp_schedules
taskset -c 2 uv run evaluate --machine tower f32.exp_schedules
make plots/f32.exp_schedules.tower.pdf plots/tower/f32.exp_schedules.png
```

The local `x86-allocate-registers-with-masks` pass uses the unchanged xDSL
allocator and AVX-512 GP/vector pool, adding `k1`–`k7` for the quintic's blend.
The pinned xDSL pool omits masks; `k0` cannot encode a writemask. No xDSL fork
or dependency change is required. Allocation is followed by liveness verification.

`kernels/exp/init.c` returns the assembled callback for correctness tests. The
timing harness instead relocates the JIT bytes and assembled kernels into its shared
buffer. This is valid for these self-contained kernels: all branches and
RIP-relative constant references stay within the copied code. The generator
exports an end label to delimit each kernel without adding instructions. Equivalent
assembler encoding differences remain; relocation does not rewrite instructions.

#### Expansion contracts and capacity

All four XSMM exp/polynomial operations expose register constraints before
lowering. Initialized `horner` has read-only argument/coefficient `ins` and one
`(accumulator, result)` inout; uninitialized `horner` instead has a fresh `out`.
`polynomial` has read-only argument/bindings and one `out`;
`polynomial_constants` has only `outs`. They expose preassigned register effects
as well as the constant loads' memory reads. Type equality alone is not a web.

`exp` has two pointer inouts. Its results contain the **original addresses**,
not advanced cursors; the input and output memory ranges must not overlap.
Following uses and enclosing-loop yields must use its results:

```mlir
%input_after, %output_after = xsmm.exp %input, %output length 528 : i64 degree 5 : i64
    : (!x86.reg64, !x86.reg64) -> (!x86.reg64, !x86.reg64)
```

Expansion threads both webs through loop initialization, block arguments,
yields, results and pointer adjustments. Loop restoration returns to a region's
base; a final subtraction also undoes advances between regions. Constant setup
stays at the expansion site, including inside an enclosing loop, and separate
exp operations get distinct constant labels. The benchmark ABI has no later
pointer uses, so it can discard these results.

The preservation argument is local to each replacement:

- **S:** definitions precede their uses; new loops have one block and use the
  existing structured-loop form. No surrounding operation is moved or rewritten.
- **W/T:** each destructive FMA consumes the current accumulator and produces its
  successor. Uninitialized evaluation starts with a fresh copy; zero-step
  continuation returns its existing web. Pointer arithmetic and complete loop
  tuples likewise extend, rather than split or merge, the declared pointer webs.
- **P:** external assignments are retained along each web. Fresh temporaries in
  the allocated schedule remain unassigned until allocation. Seeded polynomial
  outputs cannot be preassigned to read-only input registers. The manual LIBXSMM
  template requires its fixed registers to be reserved by the caller; it is a
  whole-kernel baseline, not an arbitrary-context preassignment strategy.
- **L:** coefficients and polynomial arguments remain read-only loop live-ins.
  Exp pointers and initialized accumulators must be explicitly carried when used
  in enclosing loops; consuming a loop live-in or reusing a consumed SSA operand
  is rejected by liveness validation. Multi-step Horner forbids accumulator/input
  aliases; a single initialized FMA can read an aliased operand before writing.

**R is a separate bound, not a consequence of these interfaces.** With at most
16 loaded vectors, cubic Horner needs at most 6 constant + 16 data + 2 temporary
ZMMs = 24; quintic Horner needs 12 + 16 + 2 = 30; the chosen quintic Estrin order
needs 12 + 16 + 4 = 32. The figures count range-reduction/reconstruction state,
not just polynomial arithmetic. Quintic uses one mask (of k1–k7). Looped kernels
need two GP cursors and one counter; an enclosing loop adds its counter. The ABI
register and other preassignments/exclusions are removed from the available pool.
Additional live-through values must be budgeted: one extra live ZMM makes the
16-vector Estrin block require 33, so that context needs smaller blocking. The
current standalone generator has no such extra live vectors; it does not search
for or automatically select a smaller compositional schedule.

`tests/test_xsmm.py` checks the high-level interfaces and invalid aliases/uses.
`tests/test_schedules.py` checks individual Horner steps, intermediate expansion
stages, external web membership and preassignments, enclosing loops, and native
execution with returned pointers at lengths 16, 64, 256, 272, 512, 528, 1024 and
1040. The pinned liveness checker catches stale/duplicate inouts and consumed loop
live-ins; it is not a complete dominance, preassignment-interference or gap-free
web verifier. Targeted assertions and capacity reasoning supplement it, rather
than treating final allocator success as proof of all the paper's conditions.

The register-contract fixes leave all 63 assembly files in the current seven-size
benchmark sweep unchanged. Multi-region sizes such as 528 and 1040 gain two final
pointer subtractions; any previous CompXSMM timings for those sizes would require
remeasurement. Neither size is in the current plotted datasets.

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
`src/autotuner/machines.py`; result files must use the current `machine` field
rather than the legacy `target` field.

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

A machine is either written into `STATIC_MACHINES` in
`src/autotuner/machines.py` or detected into `machines/<name>.json` by
`uv run machine-profile --name <name>`; see [Setting up a new
machine](#setting-up-a-new-machine). Detection covers everything below apart
from `peak_f32`, so the rest of this section is what to fill in by hand for a
machine the paper reports — and what the detected values mean.

Fill in `family`, `isa`, `display_name`, `target_triple`, `march`, and `mtune`.
The compiler fields must be accepted by the selected compiler. Set
`libxsmm_arch` only when the machine can run the corresponding
libxsmm-generated instructions.

For a Linux computer, we offer the possibility to access hardware counters (which are more precise than the monotonic clock) through the PAPI library. It is necessary to first install PAPI (on Ubuntu: `sudo apt install papi-tools libpapi-dev`), then configure the system to grant access to the counters with `sudo sysctl -w kernel.perf_event_paranoid=-1`. Finally, verify that the `PAPI_TOT_CYC` event is available using the command `papi_avail`. If it is, add `papi` to the machine's `libs` in `src/autotuner/machines.py`. If this value is too restrictive on the host (for example `4`), PAPI-based timers can fail with errors like `Event does not exist`, including when running inside Docker.

To obtain the `freq` and `peak_f32` keys, use the information generated by this script: <https://gitlab.inria.fr/CORSE/perf-fma>

The `freq` key is provided directly, and the `peak_f32` key is calculated using the formula: `vector_size * n_fma * 2`

`freq` only matters when hardware counters are unavailable: with `papi` in
`libs`, cycles come from `PAPI_TOT_CYC` and the field is never read. `peak_f32`
is not discoverable — the vector width is in the CPU flags but the number of
FMA pipes behind it is not — so a detected profile leaves it at `0`, which the
plots read as "no peak known" and fall back to absolute throughput. It can be
added to the profile at any time afterwards: the timings are cached per kernel
in `build/<machine>/**/time.txt` and `peak` only enters when the rows are
assembled from them, so re-running `make dataset` picks up the new value
without re-measuring anything.
