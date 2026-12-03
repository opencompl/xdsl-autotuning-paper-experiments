from collections.abc import Sequence
from enum import StrEnum
from typing import cast

from xdsl.backend.register_allocatable import RegisterConstraints
from xdsl.backend.register_allocator import BlockAllocator
from xdsl.backend.register_type import RegisterAllocatedMemoryEffect
from xdsl.dialects.arith import FastMathFlagsAttr
from xdsl.dialects.builtin import (
    ArrayAttr,
    BoolAttr,
    Float32Type,
    Float64Type,
    FloatAttr,
    IntAttr,
    IntegerAttr,
    StringAttr,
    i64,
)
from xdsl.dialects.utils import FastMathFlag
from xdsl.dialects.x86.ops import (
    DM_Operation,
    DSS_Operation,
    DSSI_Operation,
    X86AsmOperation,
    X86HasRegisterConstraints,
)
from xdsl.dialects.x86.registers import (
    AVX512RegisterType,
    GeneralRegisterType,
    X86RegisterType,
    X86VectorRegisterType,
)
from xdsl.ir import Dialect, OpResult, SSAValue
from xdsl.irdl import (
    AttrSizedOperandSegments,
    AttrSizedResultSegments,
    IRDLOperation,
    ParsePropInAttrDict,
    irdl_op_definition,
    operand_def,
    opt_operand_def,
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


@irdl_op_definition
class PolynomialConstantsOp(X86HasRegisterConstraints):
    """Materialize scalar FP32 coefficients as full AVX-512 splats in place.

    Each coefficient expands to its own inline jump/data/load packet, in list
    order. ``label_prefix`` followed by the coefficient index names its data.
    The enclosing generator places this operation before any evaluation loop.
    """

    name = "xsmm.polynomial_constants"
    coefficients = prop_def(ArrayAttr[FloatAttr[Float32Type]])
    label_prefix = prop_def(StringAttr)
    registers = var_result_def(AVX512RegisterType)
    traits = traits_def(MemoryReadEffect(), RegisterAllocatedMemoryEffect())
    assembly_format = (
        "$coefficients `label_prefix` $label_prefix attr-dict `:` "
        "`(` `)` `->` `(` type($registers) `)`"
    )

    def __init__(
        self,
        coefficients: Sequence[FloatAttr[Float32Type]],
        label_prefix: str,
        registers: Sequence[AVX512RegisterType],
    ):
        super().__init__(
            result_types=(registers,),
            properties={
                "coefficients": ArrayAttr(coefficients),
                "label_prefix": StringAttr(label_prefix),
            },
        )

    def verify_(self) -> None:
        if not self.coefficients:
            raise VerifyException("polynomial coefficients must not be empty")
        if len(self.coefficients) != len(self.registers):
            raise VerifyException("expected one register per polynomial coefficient")


@irdl_op_definition
class PolynomialOp(X86HasRegisterConstraints):
    """Evaluate a constant FP32 polynomial in each AVX-512 lane.

    Coefficients are scalar constants in ascending power order. Read-only
    bindings name their existing splats, so expansion never moves or duplicates
    coefficient setup. Reassociation and contraction explicitly permit different
    rounded evaluation trees; this operation does not promise a particular one.
    Expand it before expanding PolynomialConstantsOp, while bindings are known.
    A preassigned result must be distinct from the read-only operand registers:
    their last uses can occur after the seed within the chosen evaluation tree.
    """

    name = "xsmm.polynomial"
    argument = operand_def(AVX512RegisterType)
    bindings = var_operand_def(AVX512RegisterType)
    result = result_def(AVX512RegisterType)
    coefficients = prop_def(ArrayAttr[FloatAttr[Float32Type]])
    datatype = prop_def(Float32Type)
    fastmath = prop_def(FastMathFlagsAttr)
    traits = traits_def(RegisterAllocatedMemoryEffect())
    irdl_options = (ParsePropInAttrDict(),)
    assembly_format = (
        "$argument `coefficients` $coefficients `bindings` `(` $bindings `)` "
        "attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        argument: SSAValue,
        constants: PolynomialConstantsOp,
        *,
        destination: AVX512RegisterType | None = None,
    ):
        super().__init__(
            operands=(argument, constants.registers),
            result_types=(destination or AVX512RegisterType.unallocated(),),
            properties={
                "coefficients": constants.coefficients,
                "datatype": Float32Type(),
                "fastmath": FastMathFlagsAttr(
                    (FastMathFlag.REASSOC, FastMathFlag.ALLOW_CONTRACT)
                ),
            },
        )

    def verify_(self) -> None:
        if not self.coefficients:
            raise VerifyException("polynomial coefficients must not be empty")
        if len(self.bindings) != len(self.coefficients):
            raise VerifyException("expected one binding per polynomial coefficient")
        if self.result.type.is_allocated and any(
            value.type == self.result.type for value in self.operands
        ):
            raise VerifyException(
                "polynomial preassigned result must be distinct from read-only inputs"
            )
        if (
            not {FastMathFlag.REASSOC, FastMathFlag.ALLOW_CONTRACT}
            <= self.fastmath.data
        ):
            raise VerifyException(
                "polynomial requires reassoc and contract permissions"
            )
        for coefficient, binding in zip(self.coefficients, self.bindings, strict=True):
            if not isinstance(binding, OpResult) or not isinstance(
                binding.owner, PolynomialConstantsOp
            ):
                raise VerifyException(
                    "polynomial binding must come from polynomial_constants"
                )
            constant = binding.owner.coefficients.data[binding.index]
            if coefficient.type.pack((coefficient.value.data,)) != constant.type.pack(
                (constant.value.data,)
            ):
                raise VerifyException("polynomial binding must match coefficient bits")


@irdl_op_definition
class HornerOp(X86HasRegisterConstraints):
    """Evaluate or continue an FP32 Horner recurrence in each AVX-512 lane.

    Coefficients are listed in ascending power order. Starting with
    ``accumulator``, consume them in reverse order using ``fma(acc, x, c)``.
    Each step is fused; unlike a polynomial, this operation fixes evaluation
    order. With no remaining coefficients the result is the accumulator.

    Without an accumulator, initialize with ``fma(x, c[-1], c[-2])``, then
    continue with the remaining coefficients. A single coefficient is a
    constant result. Initialization preserves x and the coefficient registers.

    An initialized recurrence consumes the accumulator through an inout pair;
    subsequent users must use the result. Multi-step recurrences require the
    accumulator to be distinct from every read-only operand, so destructive
    steps cannot overwrite an input needed by a later step. Single-step aliases
    are allowed: the one FMA reads all operands before writing its result.
    Uninitialized nonconstant recurrences require a preassigned result distinct
    from their input registers, which must survive the seed copy and early FMAs.
    """

    name = "xsmm.horner"
    argument = operand_def(AVX512RegisterType)
    accumulator = opt_operand_def(AVX512RegisterType)
    coefficients = var_operand_def(AVX512RegisterType)
    result = result_def(AVX512RegisterType)
    datatype = prop_def(Float32Type)
    traits = traits_def(RegisterAllocatedMemoryEffect())
    irdl_options = (AttrSizedOperandSegments(as_property=True),)

    def __init__(
        self,
        argument: SSAValue,
        accumulator: SSAValue | None,
        coefficients: Sequence[SSAValue],
        *,
        destination: AVX512RegisterType | None = None,
    ):
        super().__init__(
            operands=(argument, accumulator, coefficients),
            result_types=(
                destination
                if destination is not None
                else accumulator.type
                if accumulator is not None
                else AVX512RegisterType.unallocated(),
            ),
            properties={"datatype": Float32Type()},
        )

    @classmethod
    def parse(cls, parser: Parser) -> "HornerOp":
        pos = parser.pos
        argument = parser.parse_unresolved_operand()
        accumulator = None
        if parser.parse_optional_keyword("accumulator") is not None:
            parser.parse_punctuation("(")
            accumulator = parser.parse_unresolved_operand()
            parser.parse_punctuation(")")
        parser.parse_keyword("coefficients")
        coefficients = parser.parse_comma_separated_list(
            Parser.Delimiter.PAREN, parser.parse_unresolved_operand
        )
        attributes = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        function_type = parser.parse_function_type()
        has_accumulator = accumulator is not None
        operands = parser.resolve_operands(
            (argument, *((accumulator,) if has_accumulator else ()), *coefficients),
            function_type.inputs.data,
            pos,
        )
        return cls.build(
            operands=(
                operands[0],
                operands[1] if has_accumulator else None,
                operands[2 if has_accumulator else 1 :],
            ),
            result_types=function_type.outputs.data,
            properties={"datatype": attributes.pop("datatype", Float32Type())},
            attributes=attributes,
        )

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_ssa_value(self.argument)
        if self.accumulator is not None:
            printer.print_string(" accumulator(")
            printer.print_ssa_value(self.accumulator)
            printer.print_string(")")
        printer.print_string(" coefficients(")
        printer.print_list(self.coefficients, printer.print_ssa_value)
        printer.print_string(")")
        printer.print_op_attributes({**self.attributes, "datatype": self.datatype})
        printer.print_string(" : (")
        printer.print_list(self.operands, lambda v: printer.print_attribute(v.type))
        printer.print_string(") -> ")
        printer.print_attribute(self.result.type)

    def get_register_constraints(self) -> RegisterConstraints:
        ins = (self.argument, *self.coefficients)
        if self.accumulator is None:
            return RegisterConstraints(ins, (self.result,), ())
        return RegisterConstraints(ins, (), ((self.accumulator, self.result),))

    def verify_(self) -> None:
        if self.accumulator is None:
            if not self.coefficients:
                raise VerifyException("uninitialized Horner requires coefficients")
            if (
                len(self.coefficients) > 1
                and self.result.type.is_allocated
                and any(value.type == self.result.type for value in self.operands)
            ):
                raise VerifyException(
                    "Horner preassigned result must be distinct from read-only inputs"
                )
        elif self.result.type != self.accumulator.type:
            raise VerifyException("Horner result must reuse the accumulator register")
        elif len(self.coefficients) > 1 and self.accumulator in (
            self.argument,
            *self.coefficients,
        ):
            raise VerifyException(
                "multi-step Horner accumulator must be distinct from read-only inputs"
            )


@irdl_op_definition
class ExpOp(X86HasRegisterConstraints):
    """Out-of-place approximate FP32 exp over a packed, full-vector column.

    Degree selects LIBXSMM's cubic or quintic numerical contract. Input and
    output must not overlap. Both pointers are consumed through inout pairs;
    the results return the original numerical addresses in the same registers.
    Subsequent uses, including enclosing-loop yields, must use these results
    rather than the original pointer SSA values.
    """

    name = "xsmm.exp"
    input = operand_def(GeneralRegisterType)
    output = operand_def(GeneralRegisterType)
    input_out = result_def(GeneralRegisterType)
    output_out = result_def(GeneralRegisterType)
    length = prop_def(IntegerAttr)
    degree = prop_def(IntegerAttr)
    traits = traits_def(
        MemoryReadEffect(), MemoryWriteEffect(), RegisterAllocatedMemoryEffect()
    )
    assembly_format = "$input `,` $output `length` $length `degree` $degree attr-dict `:` functional-type(operands, results)"

    def __init__(self, input: SSAValue, output: SSAValue, length: int, degree: int):
        super().__init__(
            operands=[input, output],
            result_types=[input.type, output.type],
            properties={
                "length": IntegerAttr(length, i64),
                "degree": IntegerAttr(degree, i64),
            },
        )

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints(
            (), (), ((self.input, self.input_out), (self.output, self.output_out))
        )

    def verify_(self) -> None:
        if self.length.value.data <= 0 or self.length.value.data % 16:
            raise VerifyException("exp length must be positive and divisible by 16")
        if self.degree.value.data not in (3, 5):
            raise VerifyException("exp degree must be 3 or 5")
        if (
            self.input.type != self.input_out.type
            or self.output.type != self.output_out.type
        ):
            raise VerifyException("exp results must reuse the pointer registers")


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
        PolynomialConstantsOp,
        PolynomialOp,
        HornerOp,
        ExpOp,
    ],
    [],
)
