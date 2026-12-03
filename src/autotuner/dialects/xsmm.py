from collections.abc import Sequence
from enum import StrEnum
from typing import cast

from xdsl.backend.register_allocatable import RegisterConstraints
from xdsl.backend.register_allocator import BlockAllocator
from xdsl.dialects.builtin import (
    BoolAttr,
    Float32Type,
    Float64Type,
    IntAttr,
    IntegerAttr,
    StringAttr,
    i64,
)
from xdsl.dialects.x86.ops import (
    DM_Operation,
    DSS_Operation,
    DSSI_Operation,
    X86AsmOperation,
    X86HasRegisterConstraints,
)
from xdsl.dialects.x86.registers import (
    GeneralRegisterType,
    X86RegisterType,
    X86VectorRegisterType,
)
from xdsl.ir import Dialect, OpResult, SSAValue
from xdsl.irdl import (
    AttrSizedOperandSegments,
    AttrSizedResultSegments,
    IRDLOperation,
    irdl_op_definition,
    operand_def,
    prop_def,
    result_def,
    traits_def,
    var_operand_def,
    var_result_def,
)
from xdsl.parser import Parser
from xdsl.printer import Printer
from xdsl.rewriter import Rewriter
from xdsl.traits import MemoryReadEffect, MemoryWriteEffect, NoMemoryEffect
from xdsl.utils.exceptions import DiagnosticException, VerifyException


class MatmulIterator(StrEnum):
    NONE = "none"
    M = "m"
    N = "n"
    K = "k"


def _parse_variadic_operands(parser: Parser, keyword: str) -> tuple[SSAValue, ...]:
    if not parser.parse_optional_keyword(keyword):
        return ()

    operands_pos = parser.pos
    parser.parse_punctuation("(")
    unresolved_operands = parser.parse_comma_separated_list(
        Parser.Delimiter.NONE, parser.parse_unresolved_operand
    )
    parser.parse_punctuation(":")
    operand_types = parser.parse_comma_separated_list(
        Parser.Delimiter.NONE, parser.parse_type
    )
    parser.parse_punctuation(")")
    return tuple(
        parser.resolve_operands(unresolved_operands, operand_types, operands_pos)
    )


def _print_variadic_operands(
    printer: Printer, keyword: str, operands: Sequence[SSAValue]
) -> None:
    if not operands:
        return

    printer.print_string(f" {keyword}(")
    printer.print_list(operands, printer.print_ssa_value)
    printer.print_string(" : ")
    printer.print_list(operands, lambda operand: printer.print_attribute(operand.type))
    printer.print_string(")")


class AccumulatorAddOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    A vector add whose destination reuses first source register as the accumulator.
    """

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints(
            (self.source2,), (), ((self.source1, self.destination),)
        )


@irdl_op_definition
class AccumulatorAddpdOp(AccumulatorAddOp):
    name = "xsmm.accumulator.vaddpd"

    def assembly_instruction_name(self) -> str:
        return "vaddpd"


@irdl_op_definition
class AccumulatorAddpsOp(AccumulatorAddOp):
    name = "xsmm.accumulator.vaddps"

    def assembly_instruction_name(self) -> str:
        return "vaddps"


# Instructions the x86 dialect does not define yet, for loading the lanes of a
# partial vector without a mask.


@irdl_op_definition
class DM_VmovsdOp(DM_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """Load one f64 into the low lane of an xmm and zero the rest."""

    name = "xsmm.dm.vmovsd"


@irdl_op_definition
class DM_VmovssOp(DM_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """Load one f32 into the low lane of an xmm and zero the rest."""

    name = "xsmm.dm.vmovss"


@irdl_op_definition
class DSSI_Vinsertf32x4Op(
    DSSI_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """Copy a zmm with the 128-bit chunk selected by the immediate replaced by an xmm."""

    name = "xsmm.dssi.vinsertf32x4"


@irdl_op_definition
class VectorViewOp(X86AsmOperation, X86HasRegisterConstraints):
    """A vector register read as a register of another width with the same index.

    xmm3, ymm3 and zmm3 are the low 128 bits, the low 256 bits and the whole of
    one register, so the view emits no instruction: it only retypes the value,
    which lets a narrow instruction work on part of a value that lives in a
    wider register. Widening a view does not restore the upper bits, so read
    them only when the narrower value's producer defined them (a VEX or EVEX
    write zeroes them).

    The source is consumed: the result takes over its register, which the
    register allocator assigns to both, so the source may not be read after
    the view.
    """

    name = "xsmm.vector_view"

    source = operand_def(X86VectorRegisterType)
    result: OpResult[X86VectorRegisterType] = result_def(X86VectorRegisterType)

    assembly_format = "$source attr-dict `:` type($source) `->` type($result)"

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        source: SSAValue[X86VectorRegisterType],
        result_type: type[X86VectorRegisterType],
    ):
        source_type = source.type
        super().__init__(
            operands=[source],
            result_types=[
                result_type.from_index(source_type.index.data)
                if isinstance(source_type.index, IntAttr)
                else result_type.unallocated()
            ],
        )

    def assembly_line(self) -> None:
        return None

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints((), (), ((self.source, self.result),))

    def allocate_registers(self, allocator: BlockAllocator) -> None:
        # The allocator's own same-register rule gives every value one type, so
        # the index is carried across the two widths here instead.
        if not self.result.type.is_allocated:
            allocator.allocate_value(self.result)
        source, result = self.source, self.result.type
        source_type = cast(X86VectorRegisterType, source.type)
        if not source_type.is_allocated:
            assert isinstance(result.index, IntAttr)
            allocator.new_value_by_old_value[source] = (
                Rewriter.replace_value_with_new_type(
                    source, type(source_type).from_index(result.index.data)
                )
            )
        elif source_type.index != result.index:
            raise DiagnosticException(
                f"Cannot view {source_type} as {result}: the registers differ"
            )

    def verify_(self) -> None:
        source = cast(X86VectorRegisterType, self.source.type)
        result = self.result.type
        if source.is_allocated and result.is_allocated and source.index != result.index:
            raise VerifyException(
                f"{source} and {result} are different registers, so one cannot "
                "be a view of the other"
            )


@irdl_op_definition
class MatmulOp(IRDLOperation):
    """A blocked matrix multiplication over complete M, N, and K extents.

    ``iterator`` describes the pointer-result contract of the operation for the
    currently supported non-transposed inputs:

    - ``n`` leaves A unchanged and advances B by ``n * ldb`` and C by
      ``n * ldc`` elements;
    - ``m`` advances A and C by ``m`` elements and leaves B unchanged;
    - ``k`` advances A by ``k * lda`` and B by ``k`` elements and leaves C
      unchanged;
    - ``none`` passes all three matrix pointers through unchanged.

    ``ins`` are additional read-only registers. ``outs`` are additional
    loop-carried registers and have pairwise matching ``out_results``. The
    current schedule uses an ``in`` for an optional AVX-512 mask.
    """

    name = "xsmm.matmul"

    a = operand_def(GeneralRegisterType)
    b = operand_def(GeneralRegisterType)
    c = operand_def(GeneralRegisterType)
    ins = var_operand_def(X86RegisterType)
    outs = var_operand_def(X86RegisterType)

    a_out = result_def(GeneralRegisterType)
    b_out = result_def(GeneralRegisterType)
    c_out = result_def(GeneralRegisterType)
    out_results = var_result_def(X86RegisterType)

    m = prop_def(IntegerAttr)
    n = prop_def(IntegerAttr)
    k = prop_def(IntegerAttr)
    lda = prop_def(IntegerAttr)
    ldb = prop_def(IntegerAttr)
    ldc = prop_def(IntegerAttr)
    datatype = prop_def(Float32Type | Float64Type)
    aligned_a = prop_def(BoolAttr)
    aligned_c = prop_def(BoolAttr)
    iterator = prop_def(StringAttr)

    irdl_options = (
        AttrSizedOperandSegments(as_property=True),
        AttrSizedResultSegments(as_property=True),
    )

    traits = traits_def(MemoryReadEffect(), MemoryWriteEffect())

    def __init__(
        self,
        a: SSAValue,
        b: SSAValue,
        c: SSAValue,
        ins: Sequence[SSAValue] = (),
        outs: Sequence[SSAValue] = (),
        *,
        m: int,
        n: int,
        k: int,
        lda: int,
        ldb: int,
        ldc: int,
        datatype: Float32Type | Float64Type,
        aligned_a: bool,
        aligned_c: bool,
        iterator: MatmulIterator,
    ):
        super().__init__(
            operands=(a, b, c, ins, outs),
            result_types=(
                a.type,
                b.type,
                c.type,
                tuple(out.type for out in outs),
            ),
            properties={
                "m": IntegerAttr(m, i64),
                "n": IntegerAttr(n, i64),
                "k": IntegerAttr(k, i64),
                "lda": IntegerAttr(lda, i64),
                "ldb": IntegerAttr(ldb, i64),
                "ldc": IntegerAttr(ldc, i64),
                "datatype": datatype,
                "aligned_a": BoolAttr.from_bool(aligned_a),
                "aligned_c": BoolAttr.from_bool(aligned_c),
                "iterator": StringAttr(iterator),
            },
        )

    @classmethod
    def parse(cls, parser: Parser) -> "MatmulOp":
        operands_pos = parser.pos
        unresolved_a = parser.parse_unresolved_operand()
        parser.parse_punctuation(",")
        unresolved_b = parser.parse_unresolved_operand()
        parser.parse_punctuation(",")
        unresolved_c = parser.parse_unresolved_operand()

        attributes = parser.parse_optional_attr_dict()
        ins = _parse_variadic_operands(parser, "ins")
        outs = _parse_variadic_operands(parser, "outs")

        parser.parse_punctuation(":")
        pointer_types = parser.parse_comma_separated_list(
            Parser.Delimiter.PAREN, parser.parse_type
        )
        if len(pointer_types) != 3:
            parser.raise_error("expected exactly three pointer types")

        a, b, c = parser.resolve_operands(
            (unresolved_a, unresolved_b, unresolved_c), pointer_types, operands_pos
        )
        property_names = cls.get_irdl_definition().properties
        properties = {
            name: value for name, value in attributes.items() if name in property_names
        }
        attributes = {
            name: value
            for name, value in attributes.items()
            if name not in property_names
        }

        return cls.build(
            operands=(a, b, c, ins, outs),
            result_types=(a.type, b.type, c.type, tuple(out.type for out in outs)),
            properties=properties,
            attributes=attributes,
        )

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_ssa_value(self.a)
        printer.print_string(", ")
        printer.print_ssa_value(self.b)
        printer.print_string(", ")
        printer.print_ssa_value(self.c)

        attributes = {**self.properties, **self.attributes}
        attributes.pop("operandSegmentSizes", None)
        attributes.pop("resultSegmentSizes", None)
        if attributes:
            printer.print_op_attributes(attributes)

        _print_variadic_operands(printer, "ins", self.ins)
        _print_variadic_operands(printer, "outs", self.outs)

        printer.print_string(" : (")
        printer.print_list(
            (self.a, self.b, self.c),
            lambda operand: printer.print_attribute(operand.type),
        )
        printer.print_string(")")

    def verify_(self) -> None:
        try:
            MatmulIterator(self.iterator.data)
        except ValueError as error:
            allowed = ", ".join(iterator.value for iterator in MatmulIterator)
            raise VerifyException(
                f"iterator must be one of {allowed}, got {self.iterator.data}"
            ) from error

        integer_properties = {
            "m": self.m.value.data,
            "n": self.n.value.data,
            "k": self.k.value.data,
            "lda": self.lda.value.data,
            "ldb": self.ldb.value.data,
            "ldc": self.ldc.value.data,
        }
        for name, value in integer_properties.items():
            if value <= 0:
                raise VerifyException(f"{name} must be positive, got {value}")

        vector_length = 512 // self.datatype.bitwidth
        if self.aligned_a.value.data and self.lda.value.data % vector_length:
            raise VerifyException(
                "aligned A requires lda to be a multiple of the vector length"
            )
        if self.aligned_c.value.data and self.ldc.value.data % vector_length:
            raise VerifyException(
                "aligned C requires ldc to be a multiple of the vector length"
            )

        inputs = (
            self.a,
            self.b,
            self.c,
            *self.outs,
        )
        outputs = (
            self.a_out,
            self.b_out,
            self.c_out,
            *self.out_results,
        )
        if tuple(value.type for value in inputs) != tuple(
            value.type for value in outputs
        ):
            raise VerifyException("operand and result types must match pairwise")


@irdl_op_definition
class MatmulRegOp(IRDLOperation):
    """A blocked, register-resident matrix multiplication body.

    The operation performs ``k`` K steps, advancing A by ``k * lda`` elements
    and B by ``k`` elements for the currently supported non-transposed inputs.

    C is register-resident and represented by ``outs``, so this operation does
    not carry a C pointer.

    ``ins`` are additional read-only registers. ``outs`` are additional
    loop-carried registers and have pairwise matching ``out_results``. The
    current schedule uses ``ins`` for an optional mask and ``outs`` for C
    accumulators.
    """

    name = "xsmm.matmul_reg"

    a = operand_def(GeneralRegisterType)
    b = operand_def(GeneralRegisterType)
    ins = var_operand_def(X86RegisterType)
    outs = var_operand_def(X86RegisterType)

    a_out = result_def(GeneralRegisterType)
    b_out = result_def(GeneralRegisterType)
    out_results = var_result_def(X86RegisterType)

    m = prop_def(IntegerAttr)
    n = prop_def(IntegerAttr)
    k = prop_def(IntegerAttr)
    lda = prop_def(IntegerAttr)
    ldb = prop_def(IntegerAttr)
    datatype = prop_def(Float32Type | Float64Type)
    aligned_a = prop_def(BoolAttr)

    irdl_options = (
        AttrSizedOperandSegments(as_property=True),
        AttrSizedResultSegments(as_property=True),
    )

    traits = traits_def(MemoryReadEffect())

    def __init__(
        self,
        a: SSAValue,
        b: SSAValue,
        ins: Sequence[SSAValue] = (),
        outs: Sequence[SSAValue] = (),
        *,
        m: int,
        n: int,
        k: int,
        lda: int,
        ldb: int,
        datatype: Float32Type | Float64Type,
        aligned_a: bool,
    ):
        super().__init__(
            operands=(a, b, ins, outs),
            result_types=(
                a.type,
                b.type,
                tuple(out.type for out in outs),
            ),
            properties={
                "m": IntegerAttr(m, i64),
                "n": IntegerAttr(n, i64),
                "k": IntegerAttr(k, i64),
                "lda": IntegerAttr(lda, i64),
                "ldb": IntegerAttr(ldb, i64),
                "datatype": datatype,
                "aligned_a": BoolAttr.from_bool(aligned_a),
            },
        )

    @classmethod
    def parse(cls, parser: Parser) -> "MatmulRegOp":
        operands_pos = parser.pos
        unresolved_a = parser.parse_unresolved_operand()
        parser.parse_punctuation(",")
        unresolved_b = parser.parse_unresolved_operand()

        attributes = parser.parse_optional_attr_dict()
        ins = _parse_variadic_operands(parser, "ins")
        outs = _parse_variadic_operands(parser, "outs")

        parser.parse_punctuation(":")
        pointer_types = parser.parse_comma_separated_list(
            Parser.Delimiter.PAREN, parser.parse_type
        )
        if len(pointer_types) != 2:
            parser.raise_error("expected exactly two pointer types")

        a, b = parser.resolve_operands(
            (unresolved_a, unresolved_b), pointer_types, operands_pos
        )
        property_names = cls.get_irdl_definition().properties
        properties = {
            name: value for name, value in attributes.items() if name in property_names
        }
        attributes = {
            name: value
            for name, value in attributes.items()
            if name not in property_names
        }

        return cls.build(
            operands=(a, b, ins, outs),
            result_types=(a.type, b.type, tuple(out.type for out in outs)),
            properties=properties,
            attributes=attributes,
        )

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_ssa_value(self.a)
        printer.print_string(", ")
        printer.print_ssa_value(self.b)

        attributes = {**self.properties, **self.attributes}
        attributes.pop("operandSegmentSizes", None)
        attributes.pop("resultSegmentSizes", None)
        if attributes:
            printer.print_op_attributes(attributes)

        _print_variadic_operands(printer, "ins", self.ins)
        _print_variadic_operands(printer, "outs", self.outs)

        printer.print_string(" : (")
        printer.print_list(
            (self.a, self.b),
            lambda operand: printer.print_attribute(operand.type),
        )
        printer.print_string(")")

    def verify_(self) -> None:
        integer_properties = {
            "m": self.m.value.data,
            "n": self.n.value.data,
            "k": self.k.value.data,
            "lda": self.lda.value.data,
            "ldb": self.ldb.value.data,
        }
        for name, value in integer_properties.items():
            if value <= 0:
                raise VerifyException(f"{name} must be positive, got {value}")

        vector_length = 512 // self.datatype.bitwidth
        if self.aligned_a.value.data and self.lda.value.data % vector_length:
            raise VerifyException(
                "aligned A requires lda to be a multiple of the vector length"
            )

        inputs = (
            self.a,
            self.b,
            *self.outs,
        )
        outputs = (
            self.a_out,
            self.b_out,
            *self.out_results,
        )
        if tuple(value.type for value in inputs) != tuple(
            value.type for value in outputs
        ):
            raise VerifyException("operand and result types must match pairwise")


XSMM = Dialect(
    "xsmm",
    [
        AccumulatorAddpdOp,
        AccumulatorAddpsOp,
        DM_VmovsdOp,
        DM_VmovssOp,
        DSSI_Vinsertf32x4Op,
        MatmulOp,
        MatmulRegOp,
        VectorViewOp,
    ],
    [],
)
