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

PLOTS =

# Paper snapshots are independent of the datasets the current generator can
# reproduce. Prefer them for these figures without changing `make dataset`.
matmul_data = $(if $(wildcard data/matmul-paper/$(1)),data/matmul-paper/$(1),data/$(1))
PAPER_MACHINES = $(notdir $(wildcard data/matmul-paper/*))
.SECONDEXPANSION:

# PLOTS += plots/neon/f64.ttile_squares.png
# PLOTS += plots/neon/f64.ttile_combined.png
# PLOTS += plots/neon/f64.heatmap.png

PLOTS += plots/tower/f64.ttile_squares.png
PLOTS += plots/tower/f64.ttile_combined.png
PLOTS += plots/tower/f64.heatmap.png

# PLOTS += plots/pinocchio/f64.ttile_squares.png
# PLOTS += plots/pinocchio/f64.ttile_combined.png
# PLOTS += plots/pinocchio/f64.heatmap.png

PLOTS += plots/rapper/f64.ttile_squares.png
PLOTS += plots/rapper/f64.ttile_combined.png
PLOTS += plots/rapper/f64.heatmap.png

# The grid is not committed until a machine has actually run it, so plot
# whichever machines have the data.  Naming them outright breaks `make plots`
# everywhere else: a pattern rule whose prerequisite cannot be built is
# "No rule to make target".
PLOTS += $(foreach m,$(patsubst data/%/f64.nanokernel_grid.jsonl,%,$(wildcard data/*/f64.nanokernel_grid.jsonl)),plots/f64.nanokernel_grid.$(m).pdf)
PLOTS += $(foreach m,$(PAPER_MACHINES),plots/f64.nanokernel_grid.$(m).pdf)

# Only draw exp for machines that have collected its initial seven lengths.
EXP_MACHINES = $(patsubst data/%/f32.exp.jsonl,%,$(wildcard data/*/f32.exp.jsonl))
PLOTS += $(foreach m,$(EXP_MACHINES),plots/f32.exp.$(m).pdf plots/$(m)/f32.exp.png)

# The squares figure, both data types, for the machines whose sweep has
# actually been run with every implementation it draws.  Same reason the grid
# is globbed rather than named -- a target whose data is absent stops `make
# plots` everywhere -- except that here the file can also be present and stale:
# the sweeps gained CompXSMM + LLVM RA after some machines last ran them, and
# `plot-squares` refuses a dataset missing a variant rather than quietly drawing
# a thinner figure.  So this tests the contents, not the name, and a machine
# joins the list once it has re-run `make dataset`.
squares_ready = $(patsubst data/%/$(1).squares.jsonl,%,\
    $(shell grep -l compxsmm_llvm data/*/$(1).squares.jsonl 2>/dev/null))
paper_squares_ready = $(patsubst data/matmul-paper/%/$(1).squares.jsonl,%,\
    $(shell grep -l compxsmm_llvm data/matmul-paper/*/$(1).squares.jsonl 2>/dev/null))
PLOTS += $(foreach d,f32 f64,$(foreach m,$(call squares_ready,$(d)),plots/$(d).squares.$(m).pdf))
PLOTS += $(foreach d,f32 f64,$(foreach m,$(call paper_squares_ready,$(d)),plots/$(d).squares.$(m).pdf))

# One paper figure per machine, its two data types side by side, with the
# machine in the file name rather than in the figure.  The PDF is what LaTeX
# includes; the PNG is the same figure, in the machine's directory with the
# other PNGs, for looking at outside the paper.
PLOTS += plots/baselines.tower.pdf
PLOTS += plots/tower/baselines.png
PLOTS += plots/baselines.rapper.pdf
PLOTS += plots/rapper/baselines.png

BASELINES_SRC = src/plotting/plot_baselines.py src/plotting/plot_style.py

# A paper figure, so a PDF rather than a PNG, straight in plots/ with the
# machine last in the name; here `%` is the machine on its own.  One machine per
# figure: its two data types are the two panels, each a square sweep.
plots/baselines.%.pdf: $$(call matmul_data,$$*)/f32.squares.jsonl $$(call matmul_data,$$*)/f64.squares.jsonl $(BASELINES_SRC)
	uv run plot-baselines $(filter %.jsonl,$^) --output $@

# The same figure as a PNG, which is not a paper file, so it goes in the
# machine's directory the way the other PNGs do; here `%` is the machine.
plots/%/baselines.png: $$(call matmul_data,$$*)/f32.squares.jsonl $$(call matmul_data,$$*)/f64.squares.jsonl $(BASELINES_SRC)
	uv run plot-baselines $(filter %.jsonl,$^) --output $@

plots/%.ttile_squares.png: data/%.small_matrices.jsonl src/plotting/plot_ttile_squares.py
	uv run plot-ttile-squares $< --output $@

plots/%.ttile_combined.png: data/%.small_matrices.jsonl src/plotting/plot_ttile_combined.py
	uv run plot-ttile-combined $< --output $@

plots/%.heatmap.png: data/%.small_matrices.jsonl src/plotting/plot_heatmap.py
	uv run plot-heatmap $< --output $@

SQUARES_SRC = src/plotting/plot_squares.py src/plotting/plot_style.py

# A paper figure, so a PDF rather than a PNG: LaTeX gets the vector text.  It
# goes straight in plots/ with the machine last in the name, the way the paper
# includes it; here `%` is the machine on its own.  One rule per data type
# rather than one shared rule: a pattern rule gets a single `%`, and the
# machine has it, so the dtype has to be spelled out in the target.
plots/f64.squares.%.pdf: $$(call matmul_data,$$*)/f64.squares.jsonl $(SQUARES_SRC)
	uv run plot-squares $< --output $@

# The f32 counterpart, drawing the same seven curves against the f32 peak, which
# the dataset carries per row.  `plot-squares` refuses a dataset missing one of
# them rather than quietly drawing a thinner figure, so this target fails until
# the machine has swept with CompXSMM + LLVM RA in it -- which is what the
# readiness test above keeps out of `make plots`.
plots/f32.squares.%.pdf: $$(call matmul_data,$$*)/f32.squares.jsonl $(SQUARES_SRC)
	uv run plot-squares $< --output $@

# Four panels with equal-sized axes, and a separate shared legend. Include
# them at natural size: panels without labels have smaller outer margins.
SQUARES_BASELINES_SRC = src/plotting/plot_squares_baselines.py src/plotting/plot_style.py src/plotting/plot_data.py
PAPER_GRID_LEFT = rapper
PAPER_GRID_RIGHT = chartreuse7
PLOTS += $(foreach m,$(PAPER_GRID_LEFT) $(PAPER_GRID_RIGHT),\
    plots/f32.squares_baselines.$(m).pdf plots/f64.squares_baselines.$(m).pdf)
PLOTS += plots/squares_baselines.legend.pdf

$(foreach m,$(PAPER_GRID_RIGHT),plots/f32.squares_baselines.$(m).pdf plots/f64.squares_baselines.$(m).pdf): YLABEL_FLAG = --no-ylabel

plots/f32.squares_baselines.%.pdf: $$(call matmul_data,$$*)/f32.squares.jsonl $(SQUARES_BASELINES_SRC)
	uv run plot-squares-baselines $< --output $@ --no-xlabel $(YLABEL_FLAG)

plots/f64.squares_baselines.%.pdf: $$(call matmul_data,$$*)/f64.squares.jsonl $(SQUARES_BASELINES_SRC)
	uv run plot-squares-baselines $< --output $@ $(YLABEL_FLAG)

plots/squares_baselines.legend.pdf: $(SQUARES_BASELINES_SRC)
	uv run plot-squares-baselines --legend-only --output $@

# A grid of K sweeps over the nano-kernels: six M values down the rows
# against seven N values across, so M keeps the y axis and the figure comes out
# one column wide. A PDF rather than a PNG so LaTeX gets the vector
# text at that size.  A paper figure, so like the squares plot it goes straight
# in plots/ with the machine last in the name; here `%` is the machine alone.
# Older datasets have no selection snapshot; changes to one that exists must
# invalidate its figure just as changes to the measurements do.
plots/f64.nanokernel_grid.%.pdf: $$(call matmul_data,$$*)/f64.nanokernel_grid.jsonl src/plotting/plot_grid.py src/plotting/plot_style.py src/plotting/plot_data.py $$(wildcard $$(call matmul_data,$$*)/f64.nanokernel_grid.plot.json)
	uv run plot-grid $< --output $@

EXP_SRC = src/plotting/plot_exp.py src/plotting/plot_style.py src/plotting/plot_data.py src/eval/datasets.py

plots/f32.exp.%.pdf: data/%/f32.exp.jsonl $(EXP_SRC)
	uv run plot-exp $< --output $@

plots/%/f32.exp.png: data/%/f32.exp.jsonl $(EXP_SRC)
	uv run plot-exp $< --output $@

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
