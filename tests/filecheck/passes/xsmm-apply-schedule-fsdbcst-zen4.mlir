// RUN: xdsl-opt %s -p 'xsmm-apply-schedule{strategy=libxsmm-skx-fsdbcst-zen4}' | filecheck %s
// RUN: xdsl-opt %s -p 'xsmm-apply-schedule{strategy=libxsmm-skx-plusnarrow}' | filecheck %s

// Five f64 lanes of M need a full zmm, so `libxsmm-skx-plusnarrow` computes
// them as `libxsmm-skx-fsdbcst-zen4` does: with only as many accumulator sets
// as it takes to have four FMA chains in flight, where LIBXSMM keeps four sets
// below an N of six, and with the five lanes of C and A loaded unmasked -- four
// in a ymm, the fifth in an xmm inserted above them.  C is still stored masked.

// CHECK:      x86_func.func @n4(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
// CHECK-NEXT:   %0 = x86.di.mov 31 : () -> !x86.reg64<r15>
// CHECK-NEXT:   %1 = x86.ks.kmovb %0 : (!x86.reg64<r15>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT:   %2 = x86.dm.vmovupd [%c] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm28>
// CHECK-NEXT:   %3 = xsmm.vector_view %2 : !x86.avx2reg<ymm28> -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %4 = x86.dm.vmovsd [%c + 32] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %5 = x86.dssi.vinsertf32x4 %3, %4, 2 : (!x86.avx512reg<zmm28>, !x86.ssereg<xmm0>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %6 = x86.dm.vmovupd [%c + 40] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm29>
// CHECK-NEXT:   %7 = xsmm.vector_view %6 : !x86.avx2reg<ymm29> -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %8 = x86.dm.vmovsd [%c + 72] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %9 = x86.dssi.vinsertf32x4 %7, %8, 2 : (!x86.avx512reg<zmm29>, !x86.ssereg<xmm0>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %10 = x86.dm.vmovupd [%c + 80] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm30>
// CHECK-NEXT:   %11 = xsmm.vector_view %10 : !x86.avx2reg<ymm30> -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %12 = x86.dm.vmovsd [%c + 112] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %13 = x86.dssi.vinsertf32x4 %11, %12, 2 : (!x86.avx512reg<zmm30>, !x86.ssereg<xmm0>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %14 = x86.dm.vmovupd [%c + 120] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm31>
// CHECK-NEXT:   %15 = xsmm.vector_view %14 : !x86.avx2reg<ymm31> -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %16 = x86.dm.vmovsd [%c + 152] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %17 = x86.dssi.vinsertf32x4 %15, %16, 2 : (!x86.avx512reg<zmm31>, !x86.ssereg<xmm0>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %18 = x86.dm.vmovupd [%a] : (!x86.reg64<rdi>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT:   %19 = xsmm.vector_view %18 : !x86.avx2reg<ymm0> -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %20 = x86.dm.vmovsd [%a + 32] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %21 = x86.dssi.vinsertf32x4 %19, %20, 2 : (!x86.avx512reg<zmm0>, !x86.ssereg<xmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %22 = x86.dm.vmovupd [%a + 40] : (!x86.reg64<rdi>) -> !x86.avx2reg<ymm1>
// CHECK-NEXT:   %23 = xsmm.vector_view %22 : !x86.avx2reg<ymm1> -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %24 = x86.dm.vmovsd [%a + 72] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %25 = x86.dssi.vinsertf32x4 %23, %24, 2 : (!x86.avx512reg<zmm1>, !x86.ssereg<xmm2>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %26 = x86.rsm.vfmadd231pd %5, %21, [%b] {broadcast} : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %27 = x86.rsm.vfmadd231pd %9, %21, [%b + 32] {broadcast} : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %28 = x86.rsm.vfmadd231pd %13, %21, [%b + 64] {broadcast} : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %29 = x86.rsm.vfmadd231pd %17, %21, [%b + 96] {broadcast} : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %30 = x86.dm.vmovupd [%a + 80] : (!x86.reg64<rdi>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT:   %31 = xsmm.vector_view %30 : !x86.avx2reg<ymm0> -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %32 = x86.dm.vmovsd [%a + 112] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %33 = x86.dssi.vinsertf32x4 %31, %32, 2 : (!x86.avx512reg<zmm0>, !x86.ssereg<xmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %34 = x86.rsm.vfmadd231pd %26, %25, [%b + 8] {broadcast} : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %35 = x86.rsm.vfmadd231pd %27, %25, [%b + 40] {broadcast} : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %36 = x86.rsm.vfmadd231pd %28, %25, [%b + 72] {broadcast} : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %37 = x86.rsm.vfmadd231pd %29, %25, [%b + 104] {broadcast} : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %38 = x86.dm.vmovupd [%a + 120] : (!x86.reg64<rdi>) -> !x86.avx2reg<ymm1>
// CHECK-NEXT:   %39 = xsmm.vector_view %38 : !x86.avx2reg<ymm1> -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %40 = x86.dm.vmovsd [%a + 152] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %41 = x86.dssi.vinsertf32x4 %39, %40, 2 : (!x86.avx512reg<zmm1>, !x86.ssereg<xmm2>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %42 = x86.rsm.vfmadd231pd %34, %33, [%b + 16] {broadcast} : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %43 = x86.rsm.vfmadd231pd %35, %33, [%b + 48] {broadcast} : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %44 = x86.rsm.vfmadd231pd %36, %33, [%b + 80] {broadcast} : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %45 = x86.rsm.vfmadd231pd %37, %33, [%b + 112] {broadcast} : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %46 = x86.ri.add %a, 160 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %47 = x86.rsm.vfmadd231pd %42, %41, [%b + 24] {broadcast} : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %48 = x86.rsm.vfmadd231pd %43, %41, [%b + 56] {broadcast} : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %49 = x86.rsm.vfmadd231pd %44, %41, [%b + 88] {broadcast} : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %50 = x86.rsm.vfmadd231pd %45, %41, [%b + 120] {broadcast} : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %51 = x86.ri.add %b, 32 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   x86.msk.vmovupd[%c], %47, %1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm28>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT:   x86.msk.vmovupd[%c + 40], %48, %1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm29>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT:   x86.msk.vmovupd[%c + 80], %49, %1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm30>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT:   x86.msk.vmovupd[%c + 120], %50, %1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm31>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT:   %52 = x86.ri.sub %46, 120 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %53 = x86.ri.sub %51, 32 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %54 = x86.ri.add %c, 40 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:   %a_out = x86.ri.sub %52, 40 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %b_out = x86.ri.add %53, 128 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %c_out = x86.ri.add %54, 120 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:   x86_func.ret
// CHECK-NEXT: }
x86_func.func @n4(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
  %a_out, %b_out, %c_out = "xsmm.matmul"(%a, %b, %c) <{m = 5 : i64, n = 4 : i64, k = 4 : i64, lda = 5 : i64, ldb = 4 : i64, ldc = 5 : i64, datatype = f64, aligned_a = false, aligned_c = false, iterator = "n", operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 1, 1, 0>}> : (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>) -> (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>)
  x86_func.ret
}


// CHECK:      x86_func.func @n2(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
// CHECK-NEXT:   %0 = x86.di.mov 31 : () -> !x86.reg64<r15>
// CHECK-NEXT:   %1 = x86.ks.kmovb %0 : (!x86.reg64<r15>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT:   %2 = x86.dm.vmovupd [%c] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm30>
// CHECK-NEXT:   %3 = xsmm.vector_view %2 : !x86.avx2reg<ymm30> -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %4 = x86.dm.vmovsd [%c + 32] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %5 = x86.dssi.vinsertf32x4 %3, %4, 2 : (!x86.avx512reg<zmm30>, !x86.ssereg<xmm0>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %6 = x86.dm.vmovupd [%c + 40] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm31>
// CHECK-NEXT:   %7 = xsmm.vector_view %6 : !x86.avx2reg<ymm31> -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %8 = x86.dm.vmovsd [%c + 72] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %9 = x86.dssi.vinsertf32x4 %7, %8, 2 : (!x86.avx512reg<zmm31>, !x86.ssereg<xmm0>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %10 = x86.get_avx_register : !x86.avx512reg<zmm28>
// CHECK-NEXT:   %11 = x86.dss.vpxord %10, %10 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm28>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %12 = x86.get_avx_register : !x86.avx512reg<zmm29>
// CHECK-NEXT:   %13 = x86.dss.vpxord %12, %12 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm29>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %14 = x86.dm.vmovupd [%a] : (!x86.reg64<rdi>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT:   %15 = xsmm.vector_view %14 : !x86.avx2reg<ymm0> -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %16 = x86.dm.vmovsd [%a + 32] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %17 = x86.dssi.vinsertf32x4 %15, %16, 2 : (!x86.avx512reg<zmm0>, !x86.ssereg<xmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %18 = x86.dm.vmovupd [%a + 40] : (!x86.reg64<rdi>) -> !x86.avx2reg<ymm1>
// CHECK-NEXT:   %19 = xsmm.vector_view %18 : !x86.avx2reg<ymm1> -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %20 = x86.dm.vmovsd [%a + 72] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %21 = x86.dssi.vinsertf32x4 %19, %20, 2 : (!x86.avx512reg<zmm1>, !x86.ssereg<xmm2>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %22 = x86.rsm.vfmadd231pd %5, %17, [%b] {broadcast} : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %23 = x86.rsm.vfmadd231pd %9, %17, [%b + 32] {broadcast} : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %24 = x86.dm.vmovupd [%a + 80] : (!x86.reg64<rdi>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT:   %25 = xsmm.vector_view %24 : !x86.avx2reg<ymm0> -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %26 = x86.dm.vmovsd [%a + 112] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %27 = x86.dssi.vinsertf32x4 %25, %26, 2 : (!x86.avx512reg<zmm0>, !x86.ssereg<xmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %28 = x86.rsm.vfmadd231pd %11, %21, [%b + 8] {broadcast} : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %29 = x86.rsm.vfmadd231pd %13, %21, [%b + 40] {broadcast} : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %30 = x86.dm.vmovupd [%a + 120] : (!x86.reg64<rdi>) -> !x86.avx2reg<ymm1>
// CHECK-NEXT:   %31 = xsmm.vector_view %30 : !x86.avx2reg<ymm1> -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %32 = x86.dm.vmovsd [%a + 152] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %33 = x86.dssi.vinsertf32x4 %31, %32, 2 : (!x86.avx512reg<zmm1>, !x86.ssereg<xmm2>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %34 = x86.rsm.vfmadd231pd %22, %27, [%b + 16] {broadcast} : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %35 = x86.rsm.vfmadd231pd %23, %27, [%b + 48] {broadcast} : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %36 = x86.ri.add %a, 160 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %37 = x86.rsm.vfmadd231pd %28, %33, [%b + 24] {broadcast} : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %38 = x86.rsm.vfmadd231pd %29, %33, [%b + 56] {broadcast} : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm1>, !x86.reg64<rsi>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %39 = x86.ri.add %b, 32 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %40 = x86.dss.vaddpd %34, %37 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm28>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %41 = x86.dss.vaddpd %35, %38 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm29>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   x86.msk.vmovupd[%c], %40, %1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm30>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT:   x86.msk.vmovupd[%c + 40], %41, %1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm31>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT:   %42 = x86.ri.sub %36, 120 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %43 = x86.ri.sub %39, 32 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %44 = x86.ri.add %c, 40 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:   %a_out = x86.ri.sub %42, 40 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %b_out = x86.ri.add %43, 64 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %c_out = x86.ri.add %44, 40 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:   x86_func.ret
// CHECK-NEXT: }
x86_func.func @n2(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
  %a_out, %b_out, %c_out = "xsmm.matmul"(%a, %b, %c) <{m = 5 : i64, n = 2 : i64, k = 4 : i64, lda = 5 : i64, ldb = 4 : i64, ldc = 5 : i64, datatype = f64, aligned_a = false, aligned_c = false, iterator = "n", operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 1, 1, 0>}> : (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>) -> (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>)
  x86_func.ret
}
