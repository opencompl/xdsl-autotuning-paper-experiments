// RUN: xdsl-opt %s -p 'xsmm-apply-schedule{strategy=libxsmm-skx-plusnarrow}' | filecheck %s

// Five f64 lanes of M need a full zmm, so `libxsmm-skx-plusnarrow` keeps
// `fsdbcst`, as `libxsmm-skx-fsdbcst-zen4`: with only as many accumulator sets
// as it takes to have four FMA chains in flight, where LIBXSMM keeps four sets
// below an N of six, and with the five lanes of C and A loaded unmasked -- four
// in a ymm, the fifth in an xmm inserted above them.  C is still stored masked.

// Four columns are four chains already: one set, nothing to zero or add back.
// CHECK-LABEL: @n4
// CHECK:       %2 = x86.dm.vmovupd [%c] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm28>
// CHECK-NEXT:  %3 = xsmm.vector_view %2 : !x86.avx2reg<ymm28> -> !x86.avx512reg<zmm28>
// CHECK-NEXT:  %4 = xsmm.dm.vmovsd [%c + 32] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK-NEXT:  %5 = xsmm.dssi.vinsertf32x4 %3, %4, 2 : (!x86.avx512reg<zmm28>, !x86.ssereg<xmm0>) -> !x86.avx512reg<zmm28>
// CHECK:       x86.dm.vmovupd [%a] : (!x86.reg64<rdi>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT:  xsmm.vector_view
// CHECK-NEXT:  xsmm.dm.vmovsd [%a + 32] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:  xsmm.dssi.vinsertf32x4
// CHECK-NOT:   x86.dmk.vmovupd
// CHECK-NOT:   x86.dss.vpxord
// CHECK-NOT:   x86.dss.vaddpd
// CHECK:       x86.msk.vmovupd[%c],
// CHECK:       x86_func.ret

// Two columns take two sets: one extra accumulator per column.
// CHECK-LABEL: @n2
// CHECK-COUNT-2: x86.dss.vpxord
// CHECK-NOT:   x86.dss.vpxord
// CHECK-COUNT-2: x86.dss.vaddpd
// CHECK-NOT:   x86.dss.vaddpd
// CHECK:       x86_func.ret

x86_func.func @n4(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
  %a_out, %b_out, %c_out = "xsmm.matmul"(%a, %b, %c) <{m = 5 : i64, n = 4 : i64, k = 4 : i64, lda = 5 : i64, ldb = 4 : i64, ldc = 5 : i64, datatype = f64, aligned_a = false, aligned_c = false, iterator = "n", operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 1, 1, 0>}> : (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>) -> (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>)
  x86_func.ret
}

x86_func.func @n2(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
  %a_out, %b_out, %c_out = "xsmm.matmul"(%a, %b, %c) <{m = 5 : i64, n = 2 : i64, k = 4 : i64, lda = 5 : i64, ldb = 4 : i64, ldc = 5 : i64, datatype = f64, aligned_a = false, aligned_c = false, iterator = "n", operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 1, 1, 0>}> : (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>) -> (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>)
  x86_func.ret
}
