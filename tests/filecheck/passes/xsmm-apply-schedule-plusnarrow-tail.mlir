// RUN: xdsl-opt %s -p 'xsmm-apply-schedule{strategy=libxsmm-skx-plusnarrow disable-regalloc=true},x86-regalloc-verify-liveness,x86-allocate-registers{arch=avx512}' -t x86-asm | filecheck %s
// RUN: xdsl-opt %s -p 'xsmm-apply-schedule{strategy=libxsmm-skx disable-regalloc=true},x86-regalloc-verify-liveness,x86-allocate-registers{arch=avx512}' -t x86-asm | filecheck %s --check-prefix WIDE

// M tiles of one f64 vector and a few lanes more.  `libxsmm-skx-plusnarrow`
// runs the leftover lanes in a ymm, the full vector and the C accumulators in
// a zmm.  The views between the two emit nothing, so each narrow FMA works on
// the zmm register its accumulator is loaded into and stored from, and on the
// low part of the zmm holding the B broadcast.  In `tail12` the four leftover
// lanes fill the ymm, so only C is masked; in `tail11` the three leftover
// lanes are masked in the ymm as well.

// CHECK:      .intel_syntax noprefix
// CHECK-NEXT: .text
// CHECK-NEXT: tail12:
// CHECK-NEXT:   mov rax, 15
// CHECK-NEXT:   kmovb k1, eax
// CHECK-NEXT:   vmovupd zmm3, [rdx]
// CHECK-NEXT:   vmovupd zmm2 {k1}{z}, [rdx+64]
// CHECK-NEXT:   vmovupd zmm1, [rdx+96]
// CHECK-NEXT:   vmovupd zmm0 {k1}{z}, [rdx+160]
// CHECK-NEXT:   vmovupd zmm4, [rdi]
// CHECK-NEXT:   vmovupd ymm5, [rdi+64]
// CHECK-NEXT:   vbroadcastsd zmm6, [rsi]
// CHECK-NEXT:   vfmadd231pd zmm3, zmm6, zmm4
// CHECK-NEXT:   vfmadd231pd ymm2, ymm6, ymm5
// CHECK-NEXT:   vbroadcastsd zmm6, [rsi+16]
// CHECK-NEXT:   add rsi, 8
// CHECK-NEXT:   add rdi, 96
// CHECK-NEXT:   vfmadd231pd zmm1, zmm6, zmm4
// CHECK-NEXT:   vfmadd231pd ymm0, ymm6, ymm5
// CHECK-NEXT:   vmovupd zmm6, [rdi]
// CHECK-NEXT:   vmovupd ymm5, [rdi+64]
// CHECK-NEXT:   vbroadcastsd zmm4, [rsi]
// CHECK-NEXT:   vfmadd231pd zmm3, zmm4, zmm6
// CHECK-NEXT:   vfmadd231pd ymm2, ymm4, ymm5
// CHECK-NEXT:   vbroadcastsd zmm4, [rsi+16]
// CHECK-NEXT:   add rsi, 8
// CHECK-NEXT:   add rdi, 96
// CHECK-NEXT:   vfmadd231pd zmm1, zmm4, zmm6
// CHECK-NEXT:   vfmadd231pd ymm0, ymm4, ymm5
// CHECK-NEXT:   vmovupd [rdx], zmm3
// CHECK-NEXT:   vmovupd [rdx+64] {k1}, zmm2
// CHECK-NEXT:   vmovupd [rdx+96], zmm1
// CHECK-NEXT:   vmovupd [rdx+160] {k1}, zmm0
// CHECK-NEXT:   sub rdi, 96
// CHECK-NEXT:   sub rsi, 16
// CHECK-NEXT:   add rdx, 96
// CHECK-NEXT:   sub rdi, 96
// CHECK-NEXT:   add rsi, 32
// CHECK-NEXT:   add rdx, 96
// CHECK-NEXT:   ret
// CHECK-NEXT: tail11:
// CHECK-NEXT:   mov rax, 7
// CHECK-NEXT:   kmovb k1, eax
// CHECK-NEXT:   vmovupd zmm3, [rdx]
// CHECK-NEXT:   vmovupd zmm2 {k1}{z}, [rdx+64]
// CHECK-NEXT:   vmovupd zmm1, [rdx+88]
// CHECK-NEXT:   vmovupd zmm0 {k1}{z}, [rdx+152]
// CHECK-NEXT:   vmovupd zmm4, [rdi]
// CHECK-NEXT:   vmovupd ymm5 {k1}{z}, [rdi+64]
// CHECK-NEXT:   vbroadcastsd zmm6, [rsi]
// CHECK-NEXT:   vfmadd231pd zmm3, zmm6, zmm4
// CHECK-NEXT:   vfmadd231pd ymm2, ymm6, ymm5
// CHECK-NEXT:   vbroadcastsd zmm6, [rsi+16]
// CHECK-NEXT:   add rsi, 8
// CHECK-NEXT:   add rdi, 88
// CHECK-NEXT:   vfmadd231pd zmm1, zmm6, zmm4
// CHECK-NEXT:   vfmadd231pd ymm0, ymm6, ymm5
// CHECK-NEXT:   vmovupd zmm6, [rdi]
// CHECK-NEXT:   vmovupd ymm5 {k1}{z}, [rdi+64]
// CHECK-NEXT:   vbroadcastsd zmm4, [rsi]
// CHECK-NEXT:   vfmadd231pd zmm3, zmm4, zmm6
// CHECK-NEXT:   vfmadd231pd ymm2, ymm4, ymm5
// CHECK-NEXT:   vbroadcastsd zmm4, [rsi+16]
// CHECK-NEXT:   add rsi, 8
// CHECK-NEXT:   add rdi, 88
// CHECK-NEXT:   vfmadd231pd zmm1, zmm4, zmm6
// CHECK-NEXT:   vfmadd231pd ymm0, ymm4, ymm5
// CHECK-NEXT:   vmovupd [rdx], zmm3
// CHECK-NEXT:   vmovupd [rdx+64] {k1}, zmm2
// CHECK-NEXT:   vmovupd [rdx+88], zmm1
// CHECK-NEXT:   vmovupd [rdx+152] {k1}, zmm0
// CHECK-NEXT:   sub rdi, 88
// CHECK-NEXT:   sub rsi, 16
// CHECK-NEXT:   add rdx, 88
// CHECK-NEXT:   sub rdi, 88
// CHECK-NEXT:   add rsi, 32
// CHECK-NEXT:   add rdx, 88
// CHECK-NEXT:   ret

// The unmodified heuristic computes the same leftover lanes in a masked zmm;
// everything else is the same.

// WIDE:      .intel_syntax noprefix
// WIDE-NEXT: .text
// WIDE-NEXT: tail12:
// WIDE-NEXT:   mov rax, 15
// WIDE-NEXT:   kmovb k1, eax
// WIDE-NEXT:   vmovupd zmm3, [rdx]
// WIDE-NEXT:   vmovupd zmm2 {k1}{z}, [rdx+64]
// WIDE-NEXT:   vmovupd zmm1, [rdx+96]
// WIDE-NEXT:   vmovupd zmm0 {k1}{z}, [rdx+160]
// WIDE-NEXT:   vmovupd zmm4, [rdi]
// WIDE-NEXT:   vmovupd zmm5 {k1}{z}, [rdi+64]
// WIDE-NEXT:   vbroadcastsd zmm6, [rsi]
// WIDE-NEXT:   vfmadd231pd zmm3, zmm6, zmm4
// WIDE-NEXT:   vfmadd231pd zmm2, zmm6, zmm5
// WIDE-NEXT:   vbroadcastsd zmm6, [rsi+16]
// WIDE-NEXT:   add rsi, 8
// WIDE-NEXT:   add rdi, 96
// WIDE-NEXT:   vfmadd231pd zmm1, zmm6, zmm4
// WIDE-NEXT:   vfmadd231pd zmm0, zmm6, zmm5
// WIDE-NEXT:   vmovupd zmm6, [rdi]
// WIDE-NEXT:   vmovupd zmm5 {k1}{z}, [rdi+64]
// WIDE-NEXT:   vbroadcastsd zmm4, [rsi]
// WIDE-NEXT:   vfmadd231pd zmm3, zmm4, zmm6
// WIDE-NEXT:   vfmadd231pd zmm2, zmm4, zmm5
// WIDE-NEXT:   vbroadcastsd zmm4, [rsi+16]
// WIDE-NEXT:   add rsi, 8
// WIDE-NEXT:   add rdi, 96
// WIDE-NEXT:   vfmadd231pd zmm1, zmm4, zmm6
// WIDE-NEXT:   vfmadd231pd zmm0, zmm4, zmm5
// WIDE-NEXT:   vmovupd [rdx], zmm3
// WIDE-NEXT:   vmovupd [rdx+64] {k1}, zmm2
// WIDE-NEXT:   vmovupd [rdx+96], zmm1
// WIDE-NEXT:   vmovupd [rdx+160] {k1}, zmm0
// WIDE-NEXT:   sub rdi, 96
// WIDE-NEXT:   sub rsi, 16
// WIDE-NEXT:   add rdx, 96
// WIDE-NEXT:   sub rdi, 96
// WIDE-NEXT:   add rsi, 32
// WIDE-NEXT:   add rdx, 96
// WIDE-NEXT:   ret
// WIDE-NEXT: tail11:
// WIDE-NEXT:   mov rax, 7
// WIDE-NEXT:   kmovb k1, eax
// WIDE-NEXT:   vmovupd zmm3, [rdx]
// WIDE-NEXT:   vmovupd zmm2 {k1}{z}, [rdx+64]
// WIDE-NEXT:   vmovupd zmm1, [rdx+88]
// WIDE-NEXT:   vmovupd zmm0 {k1}{z}, [rdx+152]
// WIDE-NEXT:   vmovupd zmm4, [rdi]
// WIDE-NEXT:   vmovupd zmm5 {k1}{z}, [rdi+64]
// WIDE-NEXT:   vbroadcastsd zmm6, [rsi]
// WIDE-NEXT:   vfmadd231pd zmm3, zmm6, zmm4
// WIDE-NEXT:   vfmadd231pd zmm2, zmm6, zmm5
// WIDE-NEXT:   vbroadcastsd zmm6, [rsi+16]
// WIDE-NEXT:   add rsi, 8
// WIDE-NEXT:   add rdi, 88
// WIDE-NEXT:   vfmadd231pd zmm1, zmm6, zmm4
// WIDE-NEXT:   vfmadd231pd zmm0, zmm6, zmm5
// WIDE-NEXT:   vmovupd zmm6, [rdi]
// WIDE-NEXT:   vmovupd zmm5 {k1}{z}, [rdi+64]
// WIDE-NEXT:   vbroadcastsd zmm4, [rsi]
// WIDE-NEXT:   vfmadd231pd zmm3, zmm4, zmm6
// WIDE-NEXT:   vfmadd231pd zmm2, zmm4, zmm5
// WIDE-NEXT:   vbroadcastsd zmm4, [rsi+16]
// WIDE-NEXT:   add rsi, 8
// WIDE-NEXT:   add rdi, 88
// WIDE-NEXT:   vfmadd231pd zmm1, zmm4, zmm6
// WIDE-NEXT:   vfmadd231pd zmm0, zmm4, zmm5
// WIDE-NEXT:   vmovupd [rdx], zmm3
// WIDE-NEXT:   vmovupd [rdx+64] {k1}, zmm2
// WIDE-NEXT:   vmovupd [rdx+88], zmm1
// WIDE-NEXT:   vmovupd [rdx+152] {k1}, zmm0
// WIDE-NEXT:   sub rdi, 88
// WIDE-NEXT:   sub rsi, 16
// WIDE-NEXT:   add rdx, 88
// WIDE-NEXT:   sub rdi, 88
// WIDE-NEXT:   add rsi, 32
// WIDE-NEXT:   add rdx, 88
// WIDE-NEXT:   ret

x86_func.func @tail12(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
  %a_out, %b_out, %c_out = "xsmm.matmul"(%a, %b, %c) <{m = 12 : i64, n = 2 : i64, k = 2 : i64, lda = 12 : i64, ldb = 2 : i64, ldc = 12 : i64, datatype = f64, aligned_a = false, aligned_c = false, iterator = "n", operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 1, 1, 0>}> : (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>) -> (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>)
  x86_func.ret
}

x86_func.func @tail11(%a: !x86.reg64<rdi>, %b: !x86.reg64<rsi>, %c: !x86.reg64<rdx>) {
  %a_out, %b_out, %c_out = "xsmm.matmul"(%a, %b, %c) <{m = 11 : i64, n = 2 : i64, k = 2 : i64, lda = 11 : i64, ldb = 2 : i64, ldc = 11 : i64, datatype = f64, aligned_a = false, aligned_c = false, iterator = "n", operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 1, 1, 0>}> : (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>) -> (!x86.reg64<rdi>, !x86.reg64<rsi>, !x86.reg64<rdx>)
  x86_func.ret
}
