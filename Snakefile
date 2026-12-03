configfile: "default.yaml"

import glob
import os
import shutil

from eval.build import tool_path
from autotuner.x86_mir import LLC_FLAGS, SPILL_ANNOTATION
from eval.datasets import (
    NANOKERNEL_VARIANTS,
    machine_base,
    machine_file,
    variant_filename,
)

########################################################################################
# Build
########################################################################################

# MKL paths (discovered via pkg-config when available)

TVM_FUNC_NAME = "tvm_matmul"

if shutil.which("pkg-config") and os.system("pkg-config --exists mkl-dynamic-ilp64-seq") == 0:
    MKL_CFLAGS = shell("pkg-config --cflags mkl-dynamic-ilp64-seq", read=True).strip()
    MKL_LIBS   = shell("pkg-config --libs mkl-dynamic-ilp64-seq", read=True).strip()
else:
    MKL_CFLAGS = ""
    MKL_LIBS = ""

# AOCL-BLAS paths. The Nix package installs AMD's BLIS fork as the `blis`
# pkg-config module.

if shutil.which("pkg-config") and os.system("pkg-config --exists blis") == 0:
    AOCL_CFLAGS = shell("pkg-config --cflags blis", read=True).strip()
    AOCL_LIBS   = shell("pkg-config --libs blis", read=True).strip()
else:
    AOCL_CFLAGS = ""
    AOCL_LIBS = ""

# Machine-specific parameters

# Resolve lazily: a rule only requires its own tools, and a changed Nix/Docker
# symlink target changes the recorded params even when PATH stays the same.
def cc(_wildcards):
    return tool_path(config["cc"])


def cc_asm(_wildcards):
    return tool_path(config.get("cc_asm", config["cc"]))

# MLIR/LLVM tools used to lower libxtcmm's transform-dialect IR. XTC resolves
# these from XTC_MLIR_PREFIX/XTC_LLVM_PREFIX, set by the Nix and Docker environments.
from xtc.utils.tools import get_mlir_prefix, get_llvm_prefix


def xtc_mlir_bin(_wildcards):
    return get_mlir_prefix(None) / "bin"


def xtc_llvm_bin(_wildcards):
    return get_llvm_prefix(None) / "bin"

from eval.machines import MACHINES

def machine_config(wildcards):
    return MACHINES[wildcards.machine]

def target_triple(wildcards):
    return machine_config(wildcards).target_triple

def compiler_march(wildcards):
    return machine_config(wildcards).march

def compiler_mtune(wildcards):
    return machine_config(wildcards).mtune

def machine_isa(wildcards):
    return machine_config(wildcards).isa

def machine_linker_flag(wildcards):
    return machine_config(wildcards).linker_flag

def machine_freq(wildcards):
    return machine_config(wildcards).freq

def machine_libs(wildcards):
    libs = machine_config(wildcards).libs
    if os.environ.get("USE_PAPI") == "1" and wildcards.machine == "ci":
        return (*libs, "papi")
    return libs

def machine_use_papi(wildcards):
    if 'papi' in machine_libs(wildcards):
        return '-DUSE_PAPI'
    return ''

def machine_env(wildcards):
    return ' '.join([f"{k}={v}" for k,v in machine_config(wildcards).env.items()])

def libxsmm_arch(wildcards):
    arch = machine_config(wildcards).libxsmm_arch
    if arch is None:
        raise ValueError(
            f"machine '{wildcards.machine}' does not support a libxsmm architecture"
        )
    return arch

def machine_libs_opts(wildcards):
    return " ".join(f"-l{x}" for x in machine_libs(wildcards))

LIBXSMM_GEMM_SOURCES = sorted(
    glob.glob("src/autotuner/libxsmm_gemm/**/*.py", recursive=True)
)

# CompXSMM currently reuses the generator modules from libxsmm_gemm, so depend on both
COMPXSMM_GEMM_SOURCES = LIBXSMM_GEMM_SOURCES + sorted(
    glob.glob("src/autotuner/compxsmm_gemm/**/*.py", recursive=True)
)

# libxtcmm reuses libxsmm_gemm's scheduling decisions plus its own emitter
LIBXTCMM_GEMM_SOURCES = LIBXSMM_GEMM_SOURCES + sorted(
    glob.glob("src/autotuner/libxtcmm_gemm/**/*.py", recursive=True)
)

BUILD_VARIANTS = (
    "naive_c",
    "naive_mlir",
    "vector_intrinsic",
    "transform_mlir",
    "transform_xdsl",
    "libxsmm",
    "mkl",
    "aocl",
    "llvm_intrinsics",
    "tvm",
    "xdsl_libxsmm",
    "compxsmm",
    "compxsmm_plusnarrow",
    "compxsmm_manual",
    "compxsmm_llvm",
    "libxtcmm",
    *NANOKERNEL_VARIANTS,
)

# Rules

wildcard_constraints:
    dtype = "f32|f64",
    kernel="matmul_colmaj",
    executable="time|test",
    machine="|".join(MACHINES),
    variant="|".join(BUILD_VARIANTS),
    other="|".join(BUILD_VARIANTS),
    nanokernel="|".join(NANOKERNEL_VARIANTS)

VARIANTS_ARITH = "naive_mlir|vector_intrinsic|transform_mlir"

rule templated_tensor:
    input: "kernels/{kernel}/mlir.mlir"
    output: machine_file(variant='tensor',ext='mlir')
    template_engine:
        "jinja2"

rule templated_vector_intrinsic:
    input: "kernels/{kernel}/vector_intrinsic.mlir"
    output: machine_file(variant='vector_intrinsic',ext='arith.mlir')
    template_engine:
        "jinja2"

rule merge_transform:
    input:
        matmul=machine_file(variant='memref',ext='mlir'),
        transform="kernels/{variant}.transform.mlir"
    output: machine_file(ext='transform.mlir')
    shell:
        './src/autotuner/merge_transform.awk {input.matmul} {input.transform} > {output}'

rule execute_transform:
    input: machine_file(ext='transform.mlir')
    output: machine_file(ext='transformed.mlir')
    params: mlir_opt=lambda _: tool_path("mlir-opt")
    shell:
        """{params.mlir_opt} {input} \
            --transform-interpreter \
            --mlir-print-op-generic \
        | xdsl-opt \
            -p test-transform-dialect-erase-schedule \
            --allow-unregistered-dialect \
            -o {output}"""

rule vector_to_arith:
    input: machine_file(variant='transform_mlir',ext='transformed.mlir')
    output: machine_file(variant='transform_mlir',ext='arith.mlir')
    params: mlir_opt=lambda _: tool_path("mlir-opt")
    shell:
        """{params.mlir_opt} {input} \
            --canonicalize \
            --lower-affine \
            --convert-vector-to-scf \
            --convert-scf-to-cf \
            -o {output}"""

rule transform_xdsl:
    input:
        "pyproject.toml",
        "src/autotuner/passes/vectorize_libxsmm.py",
        program = machine_file(variant='transform_xdsl',ext='transformed.mlir'),
    output: machine_file(variant='transform_xdsl',ext='vector.mlir')
    shell:
        """xdsl-opt -p vectorize-libxsmm{{vector-size=8}} {input.program} -o {output}"""

rule backend_xdsl:
    input:
        "pyproject.toml",
        program=machine_file(variant='transform_xdsl',ext='vector.mlir'),
    output: machine_file(variant='transform_xdsl',ext='S')
    params:
        passes=lambda wc: ",".join(config["xdsl-opt-backend-passes"][machine_isa(wc)])
    shell:
        """xdsl-opt -p '{params.passes}' -t x86-asm {input.program} -o {output}"""

rule memref_mlir:
    input: machine_file(variant='tensor',ext='mlir')
    output: machine_file(variant='memref',ext='mlir')
    params: mlir_opt=lambda _: tool_path("mlir-opt")
    shell:
        """{params.mlir_opt} {input} \
            --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' \
            -o {output}"""

rule naive_mlir:
    input: machine_file(variant='memref',ext='mlir')
    output: machine_file(variant='naive_mlir',ext='arith.mlir')
    params: mlir_opt=lambda _: tool_path("mlir-opt")
    shell:
        """{params.mlir_opt} {input} \
            --convert-linalg-to-loops \
            --convert-scf-to-cf \
            --buffer-results-to-out-params \
            -o {output}"""

rule arith_to_llvm:
    wildcard_constraints:
        variant = VARIANTS_ARITH
    input: machine_file(ext='arith.mlir')
    output: machine_file(ext='llvm.mlir')
    params: mlir_opt=lambda _: tool_path("mlir-opt")
    shell:
        """{params.mlir_opt} {input} \
            --convert-func-to-llvm=use-bare-ptr-memref-call-conv \
            --finalize-memref-to-llvm \
            --canonicalize --cse --sccp \
            --convert-vector-to-llvm=enable-x86vector \
            --convert-index-to-llvm \
            --convert-arith-to-llvm \
            --convert-ub-to-llvm \
            --convert-cf-to-llvm \
            --canonicalize --cse --sccp \
            -o {output}"""

rule mlir_to_ll:
    wildcard_constraints:
        variant = VARIANTS_ARITH
    input: machine_file(ext='llvm.mlir')
    output: machine_file(ext='ll')
    params: mlir_translate=lambda _: tool_path("mlir-translate")
    shell:
        "{params.mlir_translate} --mlir-to-llvmir {input} -o {output}"

rule asm_ll:
    wildcard_constraints:
        variant = VARIANTS_ARITH
    input: machine_file(ext='ll')
    output: machine_file(ext='S')
    params:
        target_triple=target_triple,
        compiler_march=compiler_march,
        cc=cc_asm,
    shell:
        "{params.cc} -O3 -S -fenable-matrix -Wno-override-module -target {params.target_triple} -march={params.compiler_march} -o {output} {input}"

rule asm_c:
    input: "kernels/{kernel}/naive_c.c"
    output: machine_file(variant='naive_c',ext='S')
    params:
        target_triple=target_triple,
        compiler_march=compiler_march,
        cc=cc_asm,
        dtype=lambda wildcards: {"f32": "float", "f64": "double"}[wildcards.dtype],
    shell:
        "{params.cc} -O3 -DCROWS={wildcards.m} -DCCOLS={wildcards.n} -DINNER={wildcards.k} -DDTYPE={params.dtype} -S -target {params.target_triple} -march={params.compiler_march} -o {output} {input}"

rule libxsmm_c:
    output: machine_file(kernel='matmul_colmaj',variant='libxsmm',ext='c')
    params:
        generator=lambda _: tool_path("libxsmm_gemm_generator"),
        libxsmm_arch=libxsmm_arch,
        dtype=lambda wildcards: {"f32": "SP", "f64": "DP"}[wildcards.dtype],
    shell:
        """
        # A = M * K, B = K * N, C = M * N    <- dimensions
        #     ^          ^          ^        <- leading dimensions
        # libxsmm is column-major, so this is our ABI too: it emits
        # `void matmul(A, B, C)` directly, with no wrapper.
        {params.generator} dense {output} matmul \
            {wildcards.m} {wildcards.n} {wildcards.k} \
            {wildcards.m} {wildcards.k} {wildcards.m} \
            1 1 \
            1 1 \
            {params.libxsmm_arch} \
            nopf \
            {params.dtype}
        """


rule xdsl_libxsmm_mlir:
    input: ["pyproject.toml"] + LIBXSMM_GEMM_SOURCES
    output: machine_file(kernel='matmul_colmaj',variant='xdsl_libxsmm',ext='libxsmm.mlir')
    params:
        libxsmm_arch=libxsmm_arch,
        dtype=lambda wildcards: {"f32": "SP", "f64": "DP"}[wildcards.dtype],
        c_dtype=lambda wildcards: {"f32": "float", "f64": "double"}[wildcards.dtype],
    shell:
        """
        # A = M * K, B = K * N, C = M * N    <- dimensions
        #     ^          ^          ^        <- leading dimensions
        libxsmm-gemm dense {output} matmul \
            {wildcards.m} {wildcards.n} {wildcards.k} \
            {wildcards.m} {wildcards.k} {wildcards.m} \
            1 1 \
            1 1 \
            {params.libxsmm_arch} \
            nopf \
            {params.dtype}
        """

rule xdsl_libxsmm_s:
    input:
        mlir=machine_file(variant='xdsl_libxsmm',ext='libxsmm.mlir'),
        sources=["pyproject.toml"] + LIBXSMM_GEMM_SOURCES,
    output: machine_file(variant='xdsl_libxsmm',ext='S')
    params:
        passes=",".join(config["libxsmm-gemm-passes"])
    shell:
        """
        xdsl-opt {input.mlir} -p '{params.passes}' -t x86-asm -o {output}
        """

rule compxsmm_mlir:
    input: ["pyproject.toml"] + COMPXSMM_GEMM_SOURCES
    output: machine_file(kernel='matmul_colmaj',variant='compxsmm',ext='compxsmm.mlir')
    params:
        libxsmm_arch=libxsmm_arch,
        dtype=lambda wildcards: {"f32": "SP", "f64": "DP"}[wildcards.dtype],
        c_dtype=lambda wildcards: {"f32": "float", "f64": "double"}[wildcards.dtype],
    shell:
        """
        # A = M * K, B = K * N, C = M * N    <- dimensions
        #     ^          ^          ^        <- leading dimensions
        compxsmm-gemm dense {output} matmul \
            {wildcards.m} {wildcards.n} {wildcards.k} \
            {wildcards.m} {wildcards.k} {wildcards.m} \
            1 1 \
            1 1 \
            {params.libxsmm_arch} \
            nopf \
            {params.dtype} \
            --disable-regalloc
        """

rule compxsmm_s:
    input:
        mlir=machine_file(variant='compxsmm',ext='compxsmm.mlir'),
        sources=["pyproject.toml"] + COMPXSMM_GEMM_SOURCES,
    output: machine_file(variant='compxsmm',ext='S')
    params:
        passes=lambda wc: ",".join(config["compxsmm-gemm-passes"][machine_isa(wc)])
    shell:
        """
        xdsl-opt {input.mlir} -p '{params.passes}' -t x86-asm -o {output}
        """

# The same kernel, lowered by the schedule that additionally reaches for the
# narrow nano-kernel when an M tile is shorter than half a vector.  The IR is
# CompXSMM's, so the two differ in nothing but that choice.

rule compxsmm_plusnarrow_s:
    input:
        mlir=machine_file(variant='compxsmm',ext='compxsmm.mlir'),
        sources=["pyproject.toml"] + COMPXSMM_GEMM_SOURCES,
    output: machine_file(variant='compxsmm_plusnarrow',ext='S')
    params:
        passes=lambda wc: ",".join(config["compxsmm-plusnarrow-gemm-passes"][machine_isa(wc)])
    shell:
        """
        xdsl-opt {input.mlir} -p '{params.passes}' -t x86-asm -o {output}
        """

# The same kernel with its registers allocated by llc instead of xDSL: the IR
# just before `x86-allocate-registers`, printed as LLVM Machine IR.

rule compxsmm_llvm_s:
    input:
        mlir=machine_file(variant='compxsmm',ext='compxsmm.mlir'),
        sources=["pyproject.toml", "src/autotuner/x86_mir.py"] + COMPXSMM_GEMM_SOURCES,
    output:
        mir=machine_file(variant='compxsmm_llvm',ext='mir'),
        asm=machine_file(variant='compxsmm_llvm',ext='S'),
    params:
        passes=lambda wc: ",".join(config["compxsmm-llvm-gemm-passes"][machine_isa(wc)]),
        llc=lambda _: tool_path("llc"),
        llc_flags=" ".join(LLC_FLAGS),
        spill=SPILL_ANNOTATION,
        target_triple=target_triple,
        compiler_march=compiler_march,
    shell:
        """
        xdsl-opt {input.mlir} -p '{params.passes}' -t x86-mir -o {output.mir}
        {params.llc} {params.llc_flags} -mtriple={params.target_triple} -mcpu={params.compiler_march} {output.mir} -o {output.asm}
        if grep -Eq '{params.spill}' {output.asm}; then
            echo "llc spilled registers in {output.asm}" >&2
            exit 1
        fi
        """

# The same kernel with the registers assigned by the generator and the schedule
# rather than by xDSL, so a figure can put the two side by side.

rule compxsmm_manual_mlir:
    input: ["pyproject.toml"] + COMPXSMM_GEMM_SOURCES
    output: machine_file(kernel='matmul_colmaj',variant='compxsmm_manual',ext='compxsmm.mlir')
    params:
        libxsmm_arch=libxsmm_arch,
        dtype=lambda wildcards: {"f32": "SP", "f64": "DP"}[wildcards.dtype],
    shell:
        """
        # A = M * K, B = K * N, C = M * N    <- dimensions
        #     ^          ^          ^        <- leading dimensions
        compxsmm-gemm dense {output} matmul \
            {wildcards.m} {wildcards.n} {wildcards.k} \
            {wildcards.m} {wildcards.k} {wildcards.m} \
            1 1 \
            1 1 \
            {params.libxsmm_arch} \
            nopf \
            {params.dtype}
        """

rule compxsmm_manual_s:
    input:
        mlir=machine_file(variant='compxsmm_manual',ext='compxsmm.mlir'),
        sources=["pyproject.toml"] + COMPXSMM_GEMM_SOURCES,
    output: machine_file(variant='compxsmm_manual',ext='S')
    params:
        passes=lambda wc: ",".join(config["compxsmm-manual-gemm-passes"][machine_isa(wc)])
    shell:
        """
        xdsl-opt {input.mlir} -p '{params.passes}' -t x86-asm -o {output}
        """

rule compxsmm_nanokernel_s:
    input:
        mlir=machine_file(variant='compxsmm',ext='compxsmm.mlir'),
        sources=["pyproject.toml"] + COMPXSMM_GEMM_SOURCES,
    output: machine_file(variant='{nanokernel}',ext='S')
    params:
        passes=lambda wc: ",".join(
            config["compxsmm-nanokernel-passes"][machine_isa(wc)]
        ).replace("{nanokernel}", wc.nanokernel)
    shell:
        """
        xdsl-opt {input.mlir} -p '{params.passes}' -t x86-asm -o {output}
        """

rule libxtcmm_mlir:
    input: ["pyproject.toml"] + LIBXTCMM_GEMM_SOURCES
    output: machine_file(kernel='matmul_colmaj',variant='libxtcmm',ext='xtcmm.mlir')
    params:
        libxsmm_arch=libxsmm_arch,
        dtype=lambda wildcards: {"f32": "SP", "f64": "DP"}[wildcards.dtype],
    shell:
        """
        # A = M * K, B = K * N, C = M * N    <- dimensions
        #     ^          ^          ^        <- leading dimensions
        # Emits `void matmul(A, B, C)` with the direct column-major ABI, so it links
        # into the timing/validation drivers exactly like the other variants.
        libxtcmm-gemm dense {output} matmul \
            {wildcards.m} {wildcards.n} {wildcards.k} \
            {wildcards.m} {wildcards.k} {wildcards.m} \
            1 1 \
            1 1 \
            {params.libxsmm_arch} \
            nopf \
            {params.dtype}
        """

rule libxtcmm_s:
    input:
        mlir=machine_file(variant='libxtcmm',ext='xtcmm.mlir'),
        sources=["pyproject.toml"] + LIBXTCMM_GEMM_SOURCES,
    output: machine_file(variant='libxtcmm',ext='S')
    params:
        passes=lambda wc: ",".join(config["libxtcmm-gemm-passes"][machine_isa(wc)]),
        triple=target_triple,
        march=compiler_march,
        mlir_opt=lambda wc: tool_path(str(xtc_mlir_bin(wc) / "mlir-opt")),
        mlir_translate=lambda wc: tool_path(str(xtc_mlir_bin(wc) / "mlir-translate")),
        opt=lambda wc: tool_path(str(xtc_llvm_bin(wc) / "opt")),
        llc=lambda wc: tool_path(str(xtc_llvm_bin(wc) / "llc")),
    shell:
        """
        # libxtcmm lowers with the Nix/Docker mlir-opt, mlir-translate, opt and
        # llc. Their paths are resolved through XTC's prefix helpers only when
        # this rule is selected, which gives a clear error if they are unavailable.
        # Replay XTC's own lowering here: apply the transform + lower to the llvm
        # dialect (mlir-opt), then mlir-translate/opt/llc with XTC's options.
        {params.mlir_opt} {input.mlir} \
            -pass-pipeline="builtin.module({params.passes})" -o {output}.llvm.mlir
        {params.mlir_translate} --mlir-to-llvmir {output}.llvm.mlir -o {output}.ll
        {params.opt} -O2 --fp-contract=fast \
            -mtriple={params.triple} -mcpu={params.march} {output}.ll -o {output}.bc
        {params.llc} -O2 -filetype=asm \
            -mtriple={params.triple} -mcpu={params.march} {output}.bc -o {output}
        """

rule mkl_s:
    input: "kernels/matmul_colmaj/mkl.c"
    output: machine_file(kernel='matmul_colmaj',variant='mkl',ext='S')
    params:
        target_triple=target_triple,
        compiler_march=compiler_march,
        cc=cc,
        dtype_flag=lambda w: "-DMKL_DTYPE_IS_FLOAT=1" if w.dtype=="f32" else "-DMKL_DTYPE_IS_DOUBLE=1",
    shell:
        "{params.cc} -O3 kernels/matmul_colmaj/mkl.c {MKL_CFLAGS} -DMKL_M={wildcards.m} -DMKL_N={wildcards.n} -DMKL_K={wildcards.k} {params.dtype_flag} -S -target {params.target_triple} -march={params.compiler_march} -o {output}"

rule aocl_s:
    input: "kernels/matmul_colmaj/aocl.c"
    output: machine_file(kernel='matmul_colmaj',variant='aocl',ext='S')
    params:
        target_triple=target_triple,
        compiler_march=compiler_march,
        cc=cc,
        dtype_flag=lambda w: "-DAOCL_DTYPE_IS_FLOAT=1" if w.dtype=="f32" else "-DAOCL_DTYPE_IS_DOUBLE=1",
    shell:
        "{params.cc} -O3 kernels/matmul_colmaj/aocl.c {AOCL_CFLAGS} -DAOCL_M={wildcards.m} -DAOCL_N={wildcards.n} -DAOCL_K={wildcards.k} {params.dtype_flag} -S -target {params.target_triple} -march={params.compiler_march} -o {output}"

rule llvm_intrinsics_s:
    input: "kernels/matmul_colmaj/llvm_intrinsics.c"
    output: machine_file(kernel='matmul_colmaj',variant='llvm_intrinsics',ext='S')
    params:
        target_triple=target_triple,
        compiler_march=compiler_march,
        compiler_mtune=compiler_mtune,
        cc=cc_asm,
        dtype=lambda wildcards: {"f32": "float", "f64": "double"}[wildcards.dtype],
    shell:
        "{params.cc} -O3 -c kernels/matmul_colmaj/llvm_intrinsics.c -DM={wildcards.m} -DN={wildcards.n} -DK={wildcards.k} -DDTYPE={params.dtype} -S -fenable-matrix -target {params.target_triple} -march={params.compiler_march} -mtune={params.compiler_mtune} -o {output} -ffp-contract=fast -ffast-math -mprefer-vector-width=512"

rule tvm_c:
    input: "kernels/matmul_colmaj/tvm_matmul_wrapper.c"
    output: machine_file(kernel='matmul_colmaj',variant='tvm',ext='c')
    params:
        compiler_march=compiler_march,
        dtype=lambda wildcards: {"f32": "float32", "f64": "float64"}[wildcards.dtype],
    shell:
        """
        {{
            TVM_NUM_THREADS=1 python3.12 kernels/matmul_colmaj/tvm_matmul.py \
                --M {wildcards.m} --N {wildcards.n} --K {wildcards.k} \
                --dtype {params.dtype} --symbol {TVM_FUNC_NAME} --cpu {params.compiler_march}
            cat kernels/matmul_colmaj/tvm_matmul_wrapper.c
        }} > {output}
        """

rule tvm_s:
    input: machine_file(kernel='matmul_colmaj',variant='tvm',ext='c')
    output: machine_file(kernel='matmul_colmaj',variant='tvm',ext='S')
    params:
        target_triple=target_triple,
        compiler_march=compiler_march,
        cc=cc,
        dtype=lambda wildcards: {"f32": "MM_DTYPE_float", "f64": "MM_DTYPE_double"}[wildcards.dtype],
    shell:
                "{params.cc} -O3 -c {input} -DKERNEL_FUNC=matmul -DPACKED_FUNC={TVM_FUNC_NAME} -DMM_M={wildcards.m} -DMM_N={wildcards.n} -DMM_K={wildcards.k} -DMM_DTYPE={params.dtype} -S -target {params.target_triple} -march={params.compiler_march} -o {output}"

rule libxsmm_s:
    input: machine_file(variant='libxsmm',ext='c')
    output: machine_file(variant='libxsmm',ext='S')
    params:
        target_triple=target_triple,
        compiler_march=compiler_march,
        cc=cc,
    shell:
        "{params.cc} -O3 -DNDEBUG {input} -S -target {params.target_triple} -march={params.compiler_march} -o {output}"

# Assembly in one canonical spelling: assembled with llvm-mc, stripped of
# symbols, and disassembled in Intel syntax, so that `.S` files written by
# different tools in different syntaxes can be compared as text.  Without
# symbols, objdump names every branch target <L0>, <L1>, ...
rule normalize_asm:
    input: machine_file(ext='S')
    output: machine_file(ext='normalized.s')
    params:
        target_triple=target_triple,
    shell:
        """
        llvm-mc -triple={params.target_triple} -filetype=obj -o {output}.o {input}
        llvm-objcopy --strip-all {output}.o
        llvm-objdump -d --no-show-raw-insn --no-addresses --symbolize-operands -M intel {output}.o \
            | tail -n +6 > {output}
        rm {output}.o
        """

# The differences between two variants' normalized assembly, without context
# lines, so that the diff does not depend on the code around each change.
rule asm_diff:
    input:
        a=machine_file(ext='normalized.s'),
        b=machine_file(variant='{other}', ext='normalized.s'),
    output: machine_file(ext='vs.{other}.diff')
    shell:
        # diff exits 1 when the files differ, which is a result here, not an error.
        "diff -U0 --label {wildcards.other} --label {wildcards.variant} {input.b} {input.a} > {output} || [ $? -eq 1 ]"

# Fails, printing the diff of the diffs, unless xdsl_libxsmm differs from
# libxsmm only the way the reference diff does: libxsmm's C wrapper saves every
# callee-saved register, stores its arguments to the stack and reloads them,
# and ends in vzeroupper.  Which registers xDSL saves depends on the kernel,
# as do the hunks' line numbers, so those lines may differ from the reference.
rule asm_same_as_libxsmm:
    input:
        diff=machine_file(variant='xdsl_libxsmm', ext='vs.libxsmm.diff'),
        reference="tests/libxsmm/xdsl_libxsmm.vs.libxsmm.diff",
    output: machine_file(variant='xdsl_libxsmm', ext='vs.libxsmm.same')
    shell:
        r"""
        unexpected=$(diff {input.reference} {input.diff} | grep '^[<>]' \
            | grep -v '^[<>] \(@@\|-[[:space:]]*\(push\|pop\)[[:space:]]\)' || true)
        if [ -n "$unexpected" ]; then
            diff {input.reference} {input.diff} || true
            exit 1
        fi
        touch {output}
        """

rule executable:
    input:
        asm=machine_file(ext='S'),
        # C implementations define their own init; generated kernels link a no-op.
        init=lambda wc: [] if wc.variant in ("naive_c", "llvm_intrinsics", "mkl", "aocl", "tvm") else [f"kernels/{wc.kernel}/init.c"],
    output: machine_file(ext='{executable}.o')
    params:
        target_triple=target_triple,
        compiler_march=compiler_march,
        machine_libs_opts=machine_libs_opts,
        machine_freq=machine_freq,
        cc=cc,
        dtype=lambda wildcards: {"f32": "float", "f64": "double"}[wildcards.dtype],
        use_papi=machine_use_papi,
        mkl_libs=lambda wc: MKL_LIBS if wc.variant == "mkl" else "",
        aocl_libs=lambda wc: AOCL_LIBS if wc.variant == "aocl" else "",
        linker_flag=machine_linker_flag,
    shell:
        "{params.cc} -DCROWS={wildcards.m} -DCCOLS={wildcards.n} -DINNER={wildcards.k} -DDTYPE={params.dtype} -DFREQ={params.machine_freq} {params.use_papi} -target {params.target_triple} -march={params.compiler_march} -o {output} kernels/{wildcards.kernel}/{wildcards.executable}.c {input} {params.machine_libs_opts} {params.mkl_libs} {params.aocl_libs} {params.linker_flag}"

rule validation:
    input:  machine_file(ext='test.o')
    log:    machine_file(ext='test.log')
    shell:  '{input} > {log}'

########################################################################################
# Time
########################################################################################

rule time:
    input: machine_file(ext="time.o")
    output: machine_file(ext="time.txt")
    params: machine_env=machine_env,
    shell: 'OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 {params.machine_env} {input} > {output}'

########################################################################################
# Datasets
########################################################################################

# Select the machine by passing `--config machine=NAME` to Snakemake, setting
# MACHINE=NAME for Make, or adding MACHINE=NAME to .env. The name is either one
# of the built-in machines or a detected profile under machines/ (see
# `machine-profile`), which is how a Grid'5000 node gets measured without an
# entry being written for it by hand.
THIS_MACHINE = config["machine"]
if THIS_MACHINE not in MACHINES:
    raise ValueError(
        f"unknown machine '{THIS_MACHINE}'. Known: {', '.join(sorted(MACHINES))}. "
        "For a new machine, detect its profile first: "
        f"`uv run machine-profile --name {THIS_MACHINE}`."
    )

########################################################################################
# CI
########################################################################################

from typing import NamedTuple

class Kernel3D(NamedTuple):
    kernel: str
    m: int
    n: int
    k: int

KERNELS_CI = [
    Kernel3D("matmul_colmaj", 4, 4, 4),
    Kernel3D("matmul_colmaj", 5, 6, 7),
]

VARIANT_CI = [
    "naive_c",
    "naive_mlir",
    "vector_intrinsic",
]

# Kernel matrix sizes shared by CI test lists.
def testset_ci(machine: str, ext: str):
    return expand(
        "build/" + machine + "/{k.kernel}/{k.m}x{k.n}x{k.k}/{variant}.{dtype}." + ext,
        k=KERNELS_CI,
        variant=VARIANT_CI,
        dtype=["f32", "f64"],
    )


# Exercise XTC's F32 emitter and the complete MLIR/LLVM lowering without
# requiring the CI host to execute AVX-512 instructions.
LIBXTCMM_COMPILE_SMOKE = machine_file(
    kernel="matmul_colmaj", m="16", n="29", k="25",
    variant="libxtcmm", dtype="f32", machine="tower", ext="S"
)

# xdsl_libxsmm must emit libxsmm's instructions.  Generating needs no AVX-512
# host: full vector tiles, masked remainders, single elements, K loops, and N
# blocking.
SAME_AS_LIBXSMM = expand(
    "build/tower/matmul_colmaj/{shape}/xdsl_libxsmm.{dtype}.vs.libxsmm.same",
    shape=["1x1x1", "8x6x4", "3x5x7", "16x16x16", "17x13x9", "40x30x100", "5x50x3"],
    dtype=["f32", "f64"],
)

TESTSET_MAC = [
    # Validate CI test set neon executables
    *testset_ci(machine="neon", ext="test.log"),
    machine_file(
        kernel="matmul_colmaj", m="8", n="8", k="8",
        variant="transform_mlir", dtype="f32", machine="neon", ext="test.log"
    ),
    machine_file(
        kernel="matmul_colmaj", m="8", n="8", k="8",
        variant="transform_mlir", dtype="f32", machine="neon", ext="time.txt"
    ),
    # Generate CI test set x86 assembly
    *testset_ci(machine="ci", ext="S"),
    machine_file(
        kernel="matmul_colmaj", m="8", n="8", k="8",
        variant="transform_mlir", dtype="f32", machine="ci", ext="S"
    ),
    machine_file(
        kernel="matmul_colmaj", m="8", n="8", k="8",
        variant="vector_intrinsic", dtype="f32", machine="ci", ext="S"
    ),
    machine_file(
        kernel="matmul_colmaj", m="16", n="3", k="5",
        variant="transform_xdsl", dtype="f64", machine="tower", ext="S"
    ),
    machine_file(
        kernel="matmul_colmaj", m="32", n="6", k="5",
        variant="transform_xdsl", dtype="f64", machine="tower", ext="S"
    ),
    LIBXTCMM_COMPILE_SMOKE,
]

TESTSET_CI = [
    # Generate CI test set neon assembly
    *testset_ci(machine="neon", ext="S"),
    machine_file(
        kernel="matmul_colmaj", m="8", n="8", k="8",
        variant="transform_mlir", dtype="f32", machine="neon", ext="S"
    ),
    machine_file(
        kernel="matmul_colmaj", m="8", n="8", k="8",
        variant="vector_intrinsic", dtype="f32", machine="neon", ext="S"
    ),
    machine_file(
        kernel="matmul_colmaj", m="16", n="3", k="5",
        variant="transform_xdsl", dtype="f64", machine="tower", ext="S"
    ),
    LIBXTCMM_COMPILE_SMOKE,
    *SAME_AS_LIBXSMM,
    # Validate CI test set x86 executables
    *testset_ci(machine="ci", ext="test.log"),
    machine_file(
        kernel="matmul_colmaj", m="8", n="8", k="8",
        variant="transform_mlir", dtype="f32", machine="ci", ext="test.log"
    ),
    machine_file(
        kernel="matmul_colmaj", m="8", n="8", k="8",
        variant="transform_mlir", dtype="f32", machine="ci", ext="time.txt"
    ),
    machine_file(
        kernel="matmul_colmaj", m="8", n="8", k="8",
        variant="vector_intrinsic", dtype="f32", machine="ci", ext="time.txt"
    ),
    machine_file(
        kernel="matmul_colmaj", m="5", n="6", k="7",
        variant="transform_mlir", dtype="f32", machine="ci", ext="time.txt"
    ),
]

# Functional coverage for the Python XSMM generators.
KERNELS_XSMM_AVX512 = [
    Kernel3D("matmul_colmaj", 34, 5, 16),  # fully unrolled K, multiple M tiles
    Kernel3D("matmul_colmaj", 16, 29, 16),  # fully unrolled K, multiple N blocks
    Kernel3D("matmul_colmaj", 34, 5, 24),  # exact tiled K loop
    Kernel3D("matmul_colmaj", 34, 5, 25),  # tiled K loop plus remainder
]

# For machines that can execute the AVX-512 ISA
TESTSET_AVX512 = [
    *expand(
        machine_file(
            kernel="matmul_colmaj", m="16", n="3", k="5", dtype="f64",
            machine=THIS_MACHINE,
            ext="test.log",
        ),
        variant=[
            "transform_xdsl",
            "llvm_intrinsics",
            "libxsmm",
            "xdsl_libxsmm",
            "compxsmm",
            "libxtcmm",
            "mkl",
            "aocl",
        ],
    ),
    machine_file(
        kernel="matmul_colmaj", m="16", n="29", k="25", dtype="f64",
        machine=THIS_MACHINE, variant="libxtcmm", ext="test.log",
    ),
    # One directly supported tile per pinned nano-kernel. Loop construction is
    # disabled for these variants, so each shape must fit one invocation.
    machine_file(
        kernel="matmul_colmaj", m="8", n="28", k="16", dtype="f64",
        machine=THIS_MACHINE, variant="libxsmm-skx-fsdbcst", ext="test.log",
    ),
    machine_file(
        kernel="matmul_colmaj", m="16", n="14", k="16", dtype="f64",
        machine=THIS_MACHINE, variant="libxsmm-skx-nofsdbcst", ext="test.log",
    ),
    # M=2 is a whole xmm tile for narrow fsdbcst, rather than the masked zmm
    # one the other two would make of it.
    machine_file(
        kernel="matmul_colmaj", m="2", n="5", k="16", dtype="f64",
        machine=THIS_MACHINE, variant="llvm-skx-narrow-fsdbcst", ext="test.log",
    ),
    # Exercise the Python generators across M/N blocking and all K-loop strategies.
    # `compxsmm_plusnarrow` shares that schedule, and the M of 34 also puts a
    # narrow remainder tile after the wide ones.
    *expand(
        "build/"
        + THIS_MACHINE
        + "/{case.kernel}/{case.m}x{case.n}x{case.k}/{variant}.f64.test.log",
        case=KERNELS_XSMM_AVX512,
        variant=[
            "xdsl_libxsmm",
            "compxsmm",
            "compxsmm_manual",
            "compxsmm_plusnarrow",
            "compxsmm_llvm",
        ],
    ),
    # Where plusnarrow parts company with the heuristic: an M tile of three f64
    # lanes masked into a ymm, and one of a single lane in an xmm.
    *expand(
        "build/"
        + THIS_MACHINE
        + "/{case.kernel}/{case.m}x{case.n}x{case.k}/compxsmm_plusnarrow.f64.test.log",
        case=[
            Kernel3D("matmul_colmaj", 3, 9, 25),
            Kernel3D("matmul_colmaj", 1, 7, 33),
        ],
    ),
]

TESTSET_BASE = TESTSET_MAC if THIS_MACHINE == "neon" else TESTSET_CI
TESTSET = TESTSET_BASE + (
    TESTSET_AVX512 if MACHINES[THIS_MACHINE].isa == "avx512" else []
)

rule tests:
    input: TESTSET
