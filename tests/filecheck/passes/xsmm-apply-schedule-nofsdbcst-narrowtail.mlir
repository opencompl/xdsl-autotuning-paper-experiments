// RUN: xdsl-opt %s -p 'xsmm-apply-schedule{strategy=libxsmm-skx-nofsdbcst-narrowtail}' | filecheck %s

// `libxsmm-skx-nofsdbcst-narrowtail` runs the last M vector of a tile in the
// narrowest register covering its lanes.  The tail accumulators are loaded and
// stored as masked zmm, as in `libxsmm-skx-nofsdbcst`, and viewed at the narrow
// width only around the FMAs, which read the low part of the zmm B broadcast.

// 20 f32 rows: a zmm and four lanes that fill an xmm exactly, so the tail of A
// loads unmasked.
// CHECK:      x86_func.func @exact(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
// CHECK-NEXT:   %0 = x86.di.mov 15 : () -> !x86.reg64<r15>
// CHECK-NEXT:   %1 = x86.ks.kmovw %0 : (!x86.reg64<r15>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT:   %2 = x86.dm.vmovups [%c] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %3 = x86.dmk.vmovups[%c + 64], %1 {z} : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %4 = x86.dm.vmovups [%c + 80] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %5 = x86.dmk.vmovups[%c + 144], %1 {z} : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %6 = xsmm.vector_view %3 : !x86.avx512reg<zmm29> -> !x86.ssereg<xmm29>
// CHECK-NEXT:   %7 = xsmm.vector_view %5 : !x86.avx512reg<zmm31> -> !x86.ssereg<xmm31>
// CHECK-NEXT:   %8 = x86.dm.vmovups [%a] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %9 = x86.dm.vmovups [%a + 64] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %10 = x86.dm.vbroadcastss [%b] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %11 = x86.rss.vfmadd231ps %2, %10, %8 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %12 = xsmm.vector_view %10 : !x86.avx512reg<zmm0> -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %13 = x86.rss.vfmadd231ps %6, %12, %9 : (!x86.ssereg<xmm29>, !x86.ssereg<xmm0>, !x86.ssereg<xmm2>) -> !x86.ssereg<xmm29>
// CHECK-NEXT:   %14 = x86.dm.vbroadcastss [%b + 8] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %15 = x86.ri.add %b, 4 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %16 = x86.ri.add %a, 80 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %17 = x86.rss.vfmadd231ps %4, %14, %8 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %18 = xsmm.vector_view %14 : !x86.avx512reg<zmm0> -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %19 = x86.rss.vfmadd231ps %7, %18, %9 : (!x86.ssereg<xmm31>, !x86.ssereg<xmm0>, !x86.ssereg<xmm2>) -> !x86.ssereg<xmm31>
// CHECK-NEXT:   %20 = x86.dm.vmovups [%16] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %21 = x86.dm.vmovups [%16 + 64] : (!x86.reg64<rdi>) -> !x86.ssereg<xmm2>
// CHECK-NEXT:   %22 = x86.dm.vbroadcastss [%15] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %23 = x86.rss.vfmadd231ps %11, %22, %20 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:   %24 = xsmm.vector_view %22 : !x86.avx512reg<zmm0> -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %25 = x86.rss.vfmadd231ps %13, %24, %21 : (!x86.ssereg<xmm29>, !x86.ssereg<xmm0>, !x86.ssereg<xmm2>) -> !x86.ssereg<xmm29>
// CHECK-NEXT:   %26 = x86.dm.vbroadcastss [%15 + 8] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %27 = x86.ri.add %15, 4 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %28 = x86.ri.add %16, 80 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %29 = x86.rss.vfmadd231ps %17, %26, %20 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %30 = xsmm.vector_view %26 : !x86.avx512reg<zmm0> -> !x86.ssereg<xmm0>
// CHECK-NEXT:   %31 = x86.rss.vfmadd231ps %19, %30, %21 : (!x86.ssereg<xmm31>, !x86.ssereg<xmm0>, !x86.ssereg<xmm2>) -> !x86.ssereg<xmm31>
// CHECK-NEXT:   %32 = xsmm.vector_view %25 : !x86.ssereg<xmm29> -> !x86.avx512reg<zmm29>
// CHECK-NEXT:   %33 = xsmm.vector_view %31 : !x86.ssereg<xmm31> -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   x86.ms.vmovups [%c], %23 : (!x86.reg64<rdx>, !x86.avx512reg<zmm28>) -> ()
// CHECK-NEXT:   x86.msk.vmovups[%c + 64], %32, %1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm29>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT:   x86.ms.vmovups [%c + 80], %29 : (!x86.reg64<rdx>, !x86.avx512reg<zmm30>) -> ()
// CHECK-NEXT:   x86.msk.vmovups[%c + 144], %33, %1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm31>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT:   %34 = x86.ri.sub %28, 80 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %35 = x86.ri.sub %27, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %36 = x86.ri.add %c, 80 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:   %a_out = x86.ri.sub %34, 80 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %b_out = x86.ri.add %35, 16 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %c_out = x86.ri.add %36, 80 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:   x86_func.ret
// CHECK-NEXT: }

x86_func.func @exact(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
  %a_out, %b_out, %c_out = "xsmm.matmul"(%a, %b, %c) <{m = 20 : i64, n = 2 : i64, k = 2 : i64, lda = 20 : i64, ldb = 2 : i64, ldc = 20 : i64, datatype = f32, aligned_a = false, aligned_c = false, iterator = "n", operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 1, 1, 0>}> : (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>) -> (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>)
  x86_func.ret
}

// 11 f64 rows: a zmm and three lanes in a ymm, which still loads A masked.
// CHECK:      x86_func.func @masked(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
// CHECK-NEXT:   %0 = x86.di.mov 7 : () -> !x86.reg64<r15>
// CHECK-NEXT:   %1 = x86.ks.kmovb %0 : (!x86.reg64<r15>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT:   %2 = x86.dm.vmovupd [%c] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %3 = x86.dmk.vmovupd[%c + 64], %1 {z} : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   %4 = xsmm.vector_view %3 : !x86.avx512reg<zmm31> -> !x86.avx2reg<ymm31>
// CHECK-NEXT:   %5 = x86.dm.vmovupd [%a] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %6 = x86.dmk.vmovupd[%a + 64], %1 {z} : (!x86.reg64<rdi>, !x86.avx512maskreg<k1>) -> !x86.avx2reg<ymm2>
// CHECK-NEXT:   %7 = x86.dm.vbroadcastsd [%b] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %8 = x86.ri.add %b, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %9 = x86.ri.add %a, 88 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %10 = x86.rss.vfmadd231pd %2, %7, %5 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %11 = xsmm.vector_view %7 : !x86.avx512reg<zmm0> -> !x86.avx2reg<ymm0>
// CHECK-NEXT:   %12 = x86.rss.vfmadd231pd %4, %11, %6 : (!x86.avx2reg<ymm31>, !x86.avx2reg<ymm0>, !x86.avx2reg<ymm2>) -> !x86.avx2reg<ymm31>
// CHECK-NEXT:   %13 = x86.dm.vmovupd [%9] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:   %14 = x86.dmk.vmovupd[%9 + 64], %1 {z} : (!x86.reg64<rdi>, !x86.avx512maskreg<k1>) -> !x86.avx2reg<ymm2>
// CHECK-NEXT:   %15 = x86.dm.vbroadcastsd [%8] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:   %16 = x86.ri.add %8, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %17 = x86.ri.add %9, 88 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %18 = x86.rss.vfmadd231pd %10, %15, %13 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:   %19 = xsmm.vector_view %15 : !x86.avx512reg<zmm0> -> !x86.avx2reg<ymm0>
// CHECK-NEXT:   %20 = x86.rss.vfmadd231pd %12, %19, %14 : (!x86.avx2reg<ymm31>, !x86.avx2reg<ymm0>, !x86.avx2reg<ymm2>) -> !x86.avx2reg<ymm31>
// CHECK-NEXT:   %21 = xsmm.vector_view %20 : !x86.avx2reg<ymm31> -> !x86.avx512reg<zmm31>
// CHECK-NEXT:   x86.ms.vmovupd [%c], %18 : (!x86.reg64<rdx>, !x86.avx512reg<zmm30>) -> ()
// CHECK-NEXT:   x86.msk.vmovupd[%c + 64], %21, %1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm31>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT:   %22 = x86.ri.sub %17, 88 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %23 = x86.ri.sub %16, 16 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %24 = x86.ri.add %c, 88 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:   %a_out = x86.ri.sub %22, 88 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:   %b_out = x86.ri.add %23, 16 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:   %c_out = x86.ri.add %24, 0 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:   x86_func.ret
// CHECK-NEXT: }

x86_func.func @masked(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
  %a_out, %b_out, %c_out = "xsmm.matmul"(%a, %b, %c) <{m = 11 : i64, n = 1 : i64, k = 2 : i64, lda = 11 : i64, ldb = 2 : i64, ldc = 11 : i64, datatype = f64, aligned_a = false, aligned_c = false, iterator = "n", operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 1, 1, 0>}> : (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>) -> (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>)
  x86_func.ret
}
