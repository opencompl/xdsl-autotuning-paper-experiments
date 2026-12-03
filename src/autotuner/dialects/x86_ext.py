"""LIBXSMM's inline constant packet; machine instructions come from xDSL."""

from xdsl.dialects.builtin import IntegerAttr, StringAttr, i64
from xdsl.dialects.x86.ops import X86AsmOperation
from xdsl.ir import Dialect
from xdsl.irdl import attr_def, irdl_op_definition


@irdl_op_definition
class InlineConstantOp(X86AsmOperation):
    """A 64-byte splat embedded in text, with a jump over its payload.

    This is data emission, not a control-flow edge: execution continues past
    the payload. LIBXSMM deliberately pays this jump once per constant/load.
    """

    name = "x86_ext.inline_constant"
    label = attr_def(StringAttr)
    bits = attr_def(IntegerAttr)
    assembly_format = "$label `,` $bits attr-dict"

    def __init__(self, label: str, bits: int):
        super().__init__(
            attributes={"label": StringAttr(label), "bits": IntegerAttr(bits, i64)}
        )

    def assembly_line(self) -> str:
        label = self.label.data
        values = ", ".join([f"0x{self.bits.value.data:08x}"] * 16)
        return f"    jmp {label}_end\n{label}:\n    .long {values}\n{label}_end:"


X86Ext = Dialect("x86_ext", [InlineConstantOp])
