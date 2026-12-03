from typing_extensions import override
from xdsl.dialects import builtin
from xdsl.dialects.x86.registers import (
    AVX512MaskRegisterType,
    GeneralRegisterType,
    X86VectorRegisterType,
)
from xdsl.pattern_rewriter import PatternRewriter
from xdsl.rewriter import InsertPoint
from xdsl.utils.exceptions import PassFailedException

from autotuner.dialects.xsmm import MatmulOp, MatmulRegOp
from autotuner.instructions import (
    advance_pointer,
    broadcast_scalar,
    load_vector,
    multiply_add_registers,
    view_vector,
)
from autotuner.nano_kernel import (
    FloatingPointType,
    GemmDescriptor,
    NanoKernel,
    RegisterCount,
    ISAInfo,
    SupportedTile,
    TileSizes,
)
from autotuner.schedules import attach_mask
from autotuner.skx_nano_kernel_utils import (
    MatmulRegValues,
    descriptor_from_op,
    tile_sizes_from_op,
    values_from_op,
    vector_register,
)
from autotuner.skx_narrow_fsdbcst_nano_kernel import narrow_vector_type


class SkxNofsdbcstNanoKernel(NanoKernel):
    """The SKX multiple-M-vector register-broadcast nano-kernel."""

    @property
    def name(self) -> str:
        return "libxsmm-skx-nofsdbcst"

    def supported_tile_sizes(
        self,
        datatype: FloatingPointType,
        isa_info: ISAInfo,
    ) -> frozenset[SupportedTile]:
        vector_length = isa_info.vector_type.bitwidth() // datatype.bitwidth
        vector_registers = isa_info.register_capacity.vector
        return frozenset(
            SupportedTile(m, n)
            for m_vectors in range(1, 5)
            for m in range(
                (m_vectors - 1) * vector_length + 1,
                m_vectors * vector_length + 1,
            )
            for n in range(
                1,
                (vector_registers - m_vectors - 1) // m_vectors + 1,
            )
        )

    def supports(self, descriptor: GemmDescriptor, isa_info: ISAInfo) -> bool:
        return isa_info.isa == "avx512" and isinstance(
            descriptor.datatype, builtin.Float32Type | builtin.Float64Type
        )

    def _supports_tile_shape(
        self,
        descriptor: GemmDescriptor,
        tile: TileSizes,
        isa_info: ISAInfo,
    ) -> bool:
        if not self.supports(descriptor, isa_info):
            return False
        if tile.m <= 0 or tile.n <= 0 or tile.k <= 0:
            return False
        vector_length = isa_info.vector_type.bitwidth() // descriptor.datatype.bitwidth
        m_vectors = (tile.m + vector_length - 1) // vector_length
        return m_vectors >= 1

    def supports_tile(
        self,
        descriptor: GemmDescriptor,
        tile: TileSizes,
        isa_info: ISAInfo,
    ) -> bool:
        if not self._supports_tile_shape(descriptor, tile, isa_info):
            return False
        vector_length = isa_info.vector_type.bitwidth() // descriptor.datatype.bitwidth
        m_vectors = (tile.m + vector_length - 1) // vector_length
        # TODO: The translated LIBXSMM implementation currently asserts at most four
        # M vectors. Once that implementation restriction is removed, use only register
        # pressure:
        # return self.register_usage(descriptor, tile, isa_info).fits(
        #     isa_info.register_capacity
        # )
        return m_vectors <= 4 and self.register_usage(descriptor, tile, isa_info).fits(
            isa_info.register_capacity,
        )

    def register_usage(
        self,
        descriptor: GemmDescriptor,
        tile: TileSizes,
        isa_info: ISAInfo,
    ) -> RegisterCount:
        if not self._supports_tile_shape(descriptor, tile, isa_info):
            raise ValueError("unsupported SKX nofsdbcst nano-kernel tile")

        vector_length = isa_info.vector_type.bitwidth() // descriptor.datatype.bitwidth
        m_vectors = (tile.m + vector_length - 1) // vector_length
        return RegisterCount(
            general=5,
            vector=m_vectors * tile.n + m_vectors + 1,
            mask=int(tile.m % vector_length != 0),
        )

    def tail_vector_type(
        self,
        m: int,
        datatype: FloatingPointType,
        isa_info: ISAInfo,
    ) -> type[X86VectorRegisterType]:
        """Return the register type the last M vector of an ``m`` tile runs in.

        A full vector, like every other one, with the lanes past ``m`` masked.
        """
        return isa_info.vector_type

    @override
    def attach_mask(
        self,
        rewriter: PatternRewriter,
        op: MatmulOp,
        *,
        mask_tmp_reg: GeneralRegisterType,
        mask_reg: AVX512MaskRegisterType,
    ) -> MatmulOp:
        return attach_mask(
            rewriter,
            op,
            tile_size=op.m.value.data,
            vector_size=512 // op.datatype.bitwidth,
            mask_tmp_reg=mask_tmp_reg,
            mask_reg=mask_reg,
        )

    def rewrite(
        self,
        rewriter: PatternRewriter,
        op: MatmulRegOp,
        isa_info: ISAInfo,
        *,
        disable_regalloc: bool,
    ) -> None:
        descriptor = descriptor_from_op(op)
        tile = tile_sizes_from_op(op)
        if not self.supports_tile(descriptor, tile, isa_info):
            raise PassFailedException("unsupported SKX nofsdbcst nano-kernel tile")

        insert_point = InsertPoint.before(op)
        vector_type = isa_info.vector_type
        vector_length = isa_info.vector_type.bitwidth() // op.datatype.bitwidth
        values = values_from_op(op, vector_type)
        m_vectors = (tile.m + vector_length - 1) // vector_length
        element_size = op.datatype.size
        accumulators = list(values.accumulators)
        a = values.a
        b = values.b

        # The last M vector holds the tail lanes, in a register of its own
        # width; the C accumulators stay full vectors outside this kernel, so
        # its accumulators are viewed at that width only while it runs.
        tail_type = self.tail_vector_type(tile.m, op.datatype, isa_info)
        tail_lanes = tile.m - (m_vectors - 1) * vector_length
        tail_mask = (
            values.mask
            if tail_lanes < tail_type.bitwidth() // op.datatype.bitwidth
            else None
        )
        m_types = (vector_type,) * (m_vectors - 1) + (tail_type,)
        for n in range(tile.n):
            index = m_vectors - 1 + m_vectors * n
            accumulators[index] = view_vector(
                rewriter, insert_point, accumulators[index], tail_type
            )

        for _ in range(tile.k):
            a_vectors = tuple(
                load_vector(
                    rewriter,
                    insert_point,
                    op.datatype,
                    a,
                    m * vector_length * element_size,
                    vector_register(
                        1 + m, m_types[m], disable_regalloc=disable_regalloc
                    ),
                    aligned=bool(op.aligned_a.value.data),
                    mask=tail_mask if m == m_vectors - 1 else None,
                )
                for m in range(m_vectors)
            )

            for n in range(tile.n):
                b_vector = broadcast_scalar(
                    rewriter,
                    insert_point,
                    op.datatype,
                    b,
                    op.ldb.value.data * n * element_size,
                    vector_register(0, vector_type, disable_regalloc=disable_regalloc),
                )

                if n == tile.n - 1:
                    b = advance_pointer(rewriter, insert_point, b, element_size)

                for m in range(m_vectors):
                    if m == 0 and n == tile.n - 1:
                        a = advance_pointer(
                            rewriter,
                            insert_point,
                            a,
                            op.lda.value.data * element_size,
                        )

                    accumulator_index = m + m_vectors * n
                    accumulators[accumulator_index] = multiply_add_registers(
                        rewriter,
                        insert_point,
                        op.datatype,
                        accumulators[accumulator_index],
                        # The tail is the broadcast's last reader, so the
                        # view may take over its register.
                        view_vector(rewriter, insert_point, b_vector, m_types[m]),
                        a_vectors[m],
                    )

        for n in range(tile.n):
            index = m_vectors - 1 + m_vectors * n
            accumulators[index] = view_vector(
                rewriter, insert_point, accumulators[index], vector_type
            )

        result = MatmulRegValues(
            a,
            b,
            values.mask,
            tuple(accumulators),
        )
        rewriter.replace(op, [], result.vals)


class SkxNarrowTailNofsdbcstNanoKernel(SkxNofsdbcstNanoKernel):
    """``nofsdbcst`` with the tail M vector in the narrowest register covering it.

    An M tile spanning several vectors with a few lanes left over ends in a
    masked zmm under ``nofsdbcst``: the 36 f32 lanes of a 36-row tile are two
    full zmm and a zmm with 12 of its 16 lanes masked off.  This kernel runs
    that last vector in the narrowest register covering the leftover -- an xmm
    for those four lanes -- the way AOCL's kernels do, so on machines that
    split a 512-bit operation into two 256-bit halves its FMAs cost half as
    much.  The full vectors, the tiling, the register count and the mask are
    those of ``nofsdbcst``.

    Outside this kernel the tail accumulators remain zmm, loaded and stored
    under the same mask as before; they are viewed at the narrow width only for
    its FMAs, which zero the lanes above it.  The B broadcast is still one zmm,
    of which the tail FMA reads the low part.
    """

    @property
    def name(self) -> str:
        return "libxsmm-skx-nofsdbcst-narrowtail"

    @override
    def tail_vector_type(
        self,
        m: int,
        datatype: FloatingPointType,
        isa_info: ISAInfo,
    ) -> type[X86VectorRegisterType]:
        vector_length = isa_info.vector_type.bitwidth() // datatype.bitwidth
        return narrow_vector_type(
            m % vector_length or vector_length, datatype, isa_info.vector_type
        )
