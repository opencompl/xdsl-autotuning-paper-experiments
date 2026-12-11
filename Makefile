# On macs, the default machine is "neon"
ifeq ($(shell uname -s),Darwin)
MACHINE := neon
endif

ifneq ("$(wildcard .env)","")
	include .env
	export
endif

# Snakemake's main loop dispatches ~120 jobs/s whichever scheduler is chosen
# (measured on rapper: greedy 126/s, ILP 119/s), so on a DAG of sub-second jobs
# it, not the machine, is the bottleneck -- which is why the datasets are built
# by `build-dataset` instead.  Greedy still wins slightly here, and it is the
# only option on Apple Silicon, where PuLP's bundled CBC is x86_64-only.
# Override with SNAKEMAKE_SCHEDULER=ilp in .env.
SNAKEMAKE_SCHEDULER ?= greedy
SCHEDULER_FLAG = --scheduler $(SNAKEMAKE_SCHEDULER)

# only use rich logging in interactive terminal
ifeq ($(MAKE_TERMOUT),)
PROGRESS_FLAG = --quiet rules host reason
else
PROGRESS_FLAG = --logger rich
endif

RATE_FLAG = --max-jobs-per-timespan 100000/1s

.PHONY: pytest
pytest:
	uv run pytest -W error

.PHONY: filecheck
filecheck:
	uv run lit -v --order=smart tests/filecheck

.PHONY: snakemake
snakemake:
	uv run snakemake tests $(RATE_FLAG) $(SCHEDULER_FLAG) --quiet all --cores all --forceall $(if $(MACHINE),--config machine=$(MACHINE),)

.PHONY: tests
tests: pytest filecheck snakemake
	@echo "All tests passed successfully"
	@exit 0

# One process, one task per shape, every core busy -- see src/eval/build.py.
.PHONY: dataset_code
dataset_code:
	uv run build-dataset $(if $(MACHINE),--machine $(MACHINE),)

# Builds the same kernels against the test harness instead of the timing one,
# then runs them all -- see src/eval/validate.py.
.PHONY: dataset_validate
dataset_validate:
	uv run validate-dataset $(if $(MACHINE),--machine $(MACHINE),)

# --cores 1 to avoid contention issues when measuring performance.
# Run `make clean` to re-measure everything.
# Run `make clean-ours` to re-measure just our code.
# `evaluate` drives the whole thing: it has Snakemake build the kernels across
# every core, then times them one at a time, then writes each dataset's jsonl.
# Datasets sharing a shape build and measure it once.
.PHONY: dataset
dataset:
	uv run evaluate $(if $(MACHINE),--machine $(MACHINE),)

# Summarize all measured machines without building or running any benchmarks.
.PHONY: matmul-statistics
matmul-statistics:
	uv run matmul-statistics data/*/*.squares.jsonl --output data/matmul-statistics.jsonl

# Prevent Make from deleting this intermediate file
.PRECIOUS: data/$(MACHINE)/f64.bars.jsonl
data/$(MACHINE)/f64.bars.jsonl:
	uv run snakemake $(RATE_FLAG) $(SCHEDULER_FLAG) --cores 1 $@ --config machine=$(MACHINE)

# `make plots` draws the paper's three figures: the nano-kernel grid, the
# square sweeps against the baselines, and exp.  Each PDF, which LaTeX
# includes, has a PNG twin for looking at outside the paper.  The twin comes
# from the same command with only the output's extension changed, so the two
# share every size, font and label; a figure for one machine puts its PNG in
# that machine's directory, a figure spanning machines puts it beside its PDF.
PLOTS =

# The grid is not committed until a machine has actually run it, so plot
# whichever machines have the data.  Naming them outright breaks `make plots`
# everywhere else: a pattern rule whose prerequisite cannot be built is
# "No rule to make target".
GRID_MACHINES = $(patsubst data/%/f64.nanokernel_grid.jsonl,%,$(wildcard data/*/f64.nanokernel_grid.jsonl))
PLOTS += $(foreach m,$(GRID_MACHINES),plots/f64.nanokernel_grid.$(m).pdf plots/$(m)/f64.nanokernel_grid.png)

# Only draw exp for machines that have collected its initial seven lengths.
EXP_MACHINES = $(patsubst data/%/f32.exp.jsonl,%,$(wildcard data/*/f32.exp.jsonl))
PLOTS += $(foreach m,$(EXP_MACHINES),plots/f32.exp.$(m).pdf plots/$(m)/f32.exp.png)
# The paper's schedule figure: one panel per machine, side by side in a column.
EXP_SCHEDULE_PAPER = rapper chartreuse7
PLOTS += plots/f32.exp_schedules.pdf plots/f32.exp_schedules.png

SQUARES_BASELINES_SRC = src/plotting/plot_squares_baselines.py src/plotting/plot_style.py

# The paper's 2x2 grid: the square sweeps with MKL and AOCL in them, one panel
# per (machine, data type), each half the page wide, plus the legend they share
# as a fifth file to be set underneath them.  The grid puts the machines across
# and the data types down -- $(PAPER_GRID_LEFT) left of $(PAPER_GRID_RIGHT),
# f32 above f64 -- so only the left column labels the y axis and only the
# bottom row the x axis.  A panel without a label is smaller by the room the
# label took, around axes of the same size: include all four at their natural
# size and they line up.
PAPER_GRID_LEFT  = rapper
PAPER_GRID_RIGHT = chartreuse7

PLOTS += $(foreach m,$(PAPER_GRID_LEFT) $(PAPER_GRID_RIGHT),\
    plots/f32.squares_baselines.$(m).pdf plots/f64.squares_baselines.$(m).pdf \
    plots/$(m)/f32.squares_baselines.png plots/$(m)/f64.squares_baselines.png)
PLOTS += plots/squares_baselines.legend.pdf plots/squares_baselines.legend.png

# The right column of the grid inherits the left column's y axis, and the top
# row the bottom row's x axis, so those panels are drawn without its labels.
$(foreach m,$(PAPER_GRID_RIGHT),\
    plots/f32.squares_baselines.$(m).pdf plots/f64.squares_baselines.$(m).pdf \
    plots/$(m)/f32.squares_baselines.png plots/$(m)/f64.squares_baselines.png): YLABEL_FLAG = --no-ylabel

plots/f32.squares_baselines.%.pdf: data/%/f32.squares.jsonl $(SQUARES_BASELINES_SRC)
	uv run plot-squares-baselines $< --output $@ --no-xlabel $(YLABEL_FLAG)

plots/%/f32.squares_baselines.png: data/%/f32.squares.jsonl $(SQUARES_BASELINES_SRC)
	uv run plot-squares-baselines $< --output $@ --no-xlabel $(YLABEL_FLAG)

plots/f64.squares_baselines.%.pdf: data/%/f64.squares.jsonl $(SQUARES_BASELINES_SRC)
	uv run plot-squares-baselines $< --output $@ $(YLABEL_FLAG)

plots/%/f64.squares_baselines.png: data/%/f64.squares.jsonl $(SQUARES_BASELINES_SRC)
	uv run plot-squares-baselines $< --output $@ $(YLABEL_FLAG)

# The legend of the grid above, on its own so it can sit under all four panels.
# It draws from the palette rather than from a dataset, so it has no data
# prerequisite.
plots/squares_baselines.legend.pdf plots/squares_baselines.legend.png: plots/squares_baselines.legend.%: $(SQUARES_BASELINES_SRC)
	uv run plot-squares-baselines --legend-only --output $@

GRID_SRC = src/plotting/plot_grid.py src/plotting/plot_squares_baselines.py src/plotting/plot_style.py src/autotuner/skx_nano_kernel.py

# A grid of K sweeps over the nano-kernels: six M values down the rows against
# seven N values across, so M keeps the y axis and the figure comes out one
# column wide.  A paper figure, so it goes straight in plots/ with the machine
# last in the name; here `%` is the machine alone.
plots/f64.nanokernel_grid.%.pdf: data/%/f64.nanokernel_grid.jsonl $(GRID_SRC)
	uv run plot-grid $< --output $@

plots/%/f64.nanokernel_grid.png: data/%/f64.nanokernel_grid.jsonl $(GRID_SRC)
	uv run plot-grid $< --output $@

EXP_SRC = src/plotting/plot_exp.py src/plotting/plot_style.py src/plotting/plot_data.py src/eval/datasets.py

plots/f32.exp.%.pdf: data/%/f32.exp.jsonl $(EXP_SRC)
	uv run plot-exp $< --output $@

plots/%/f32.exp.png: data/%/f32.exp.jsonl $(EXP_SRC)
	uv run plot-exp $< --output $@

plots/f32.exp_schedules.pdf plots/f32.exp_schedules.png: plots/f32.exp_schedules.%: $(foreach m,$(EXP_SCHEDULE_PAPER),data/$(m)/f32.exp_schedules.jsonl) $(EXP_SRC) src/plotting/plot_squares_baselines.py
	uv run plot-exp --schedules $(filter %.jsonl,$^) --output $@

.PHONY: plots
plots: $(PLOTS)

# set up all precommit hooks
.PHONY: precommit-install
precommit-install:
	uv run prek install

# run all precommit hooks and apply them
.PHONY: precommit
precommit:
	uv run prek run --all-files

# build docker image
.PHONY: docker-build
docker-build:
	docker build -t xdsl-autotuner . --platform linux/amd64

# pull and tag the CI image locally
.PHONY: docker-pull
docker-pull:
	docker pull --platform linux/amd64 ghcr.io/opencompl/xdsl-autotuning-ci:latest
	docker tag ghcr.io/opencompl/xdsl-autotuning-ci:latest xdsl-autotuner

# run docker image
# Arjun's tip:
# Call nice to make your processor not nice (It won't let other processes run)
# Pin to core 2
# To run nice without sudo, add `your_username - nice -20` to `etc/security/limits.conf`
.PHONY: docker-run
docker-run:
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		docker run --platform linux/amd64 -v .:/src -ti xdsl-autotuner; \
	else \
		nice -n -15 taskset -c 2 docker run -e IN_DOCKER=1 --platform linux/amd64 --cap-add=SYS_ADMIN --cap-add=PERFMON --security-opt seccomp=unconfined --security-opt apparmor=unconfined --pid=host -v .:/src -ti xdsl-autotuner; \
	fi

.PHONY: docker-run-fast
docker-run-fast:
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		docker run --platform linux/amd64 -v .:/src -ti xdsl-autotuner; \
	else \
		nice -n -15 docker run -e IN_DOCKER=1 --platform linux/amd64 --cap-add=SYS_ADMIN --cap-add=PERFMON --security-opt seccomp=unconfined --security-opt apparmor=unconfined --pid=host -v .:/src -ti xdsl-autotuner; \
	fi

.PHONY: clean-ours
clean-ours:
	find build -name 'xdsl_libxsmm.*' -exec rm -f {} + 2>/dev/null || true
	find build -name 'compxsmm*' -exec rm -f {} + 2>/dev/null || true
	rm -f data/$(MACHINE)/*

.PHONY: clean
clean:
	find tests/filecheck -type d -name "Output" -exec rm -rf {} \; 2>/dev/null || true
	rm -rf build 2>/dev/null || true
	rm -f data/$(MACHINE)/*
