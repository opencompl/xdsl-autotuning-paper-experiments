// RUN: libxsmm-gemm dense %t matmul 16 5 16 16 16 16 1 1 1 1 skx nopf DP && xdsl-opt -f mlir < %t | filecheck %s
// RUN: libxsmm-gemm dense %t matmul 16 5 16 16 16 16 1 1 1 1 skx nopf DP && xdsl-opt -f mlir < %t -p x86-prologue-epilogue-insertion -t x86-asm | filecheck %s --check-prefixes CHECK-MANUAL,CHECK-LIBXSMM
// RUN: compxsmm-gemm dense %t matmul 16 5 16 16 16 16 1 1 1 1 skx nopf DP && xdsl-opt -f mlir < %t -p COMPXSMM_MANUAL_REGALLOC_PIPELINE -t x86-asm | filecheck %s --check-prefixes CHECK-MANUAL,CHECK-COMPXSMM

// CHECK-MANUAL:       .intel_syntax noprefix
// CHECK-MANUAL-NEXT:  .text
// CHECK-MANUAL-NEXT:  .globl matmul
// CHECK-MANUAL-NEXT:  matmul:
// CHECK-LIBXSMM-NEXT:      push rbp
// CHECK-LIBXSMM-NEXT:      push rbp
// CHECK-LIBXSMM-NEXT:      mov rbp, rsp
// CHECK-LIBXSMM-NEXT:      sub rsp, 240
// CHECK-LIBXSMM-NEXT:      mov r10, -64
// CHECK-LIBXSMM-NEXT:      and rsp, r10
// CHECK-LIBXSMM-NEXT:      mov r11, 0
// CHECK-LIBXSMM-NEXT:  [[SCF_N_BODY:^\S+]]:
// CHECK-LIBXSMM-NEXT:      add r11, 5
// CHECK-LIBXSMM-NEXT:      mov r10, 0
// CHECK-LIBXSMM-NEXT:  [[SCF_M_BODY:^\S+]]:
// CHECK-LIBXSMM-NEXT:      add r10, 16
// CHECK-MANUAL-NEXT:      vmovapd zmm22, [rdx]
// CHECK-MANUAL-NEXT:      vmovapd zmm23, [rdx+64]
// CHECK-MANUAL-NEXT:      vmovapd zmm24, [rdx+128]
// CHECK-MANUAL-NEXT:      vmovapd zmm25, [rdx+192]
// CHECK-MANUAL-NEXT:      vmovapd zmm26, [rdx+256]
// CHECK-MANUAL-NEXT:      vmovapd zmm27, [rdx+320]
// CHECK-MANUAL-NEXT:      vmovapd zmm28, [rdx+384]
// CHECK-MANUAL-NEXT:      vmovapd zmm29, [rdx+448]
// CHECK-MANUAL-NEXT:      vmovapd zmm30, [rdx+512]
// CHECK-MANUAL-NEXT:      vmovapd zmm31, [rdx+576]
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-LIBXSMM-NEXT:     sub rsi, 128
// CHECK-MANUAL-NEXT:      vmovapd [rdx], zmm22
// CHECK-MANUAL-NEXT:      vmovapd [rdx+64], zmm23
// CHECK-MANUAL-NEXT:      vmovapd [rdx+128], zmm24
// CHECK-MANUAL-NEXT:      vmovapd [rdx+192], zmm25
// CHECK-MANUAL-NEXT:      vmovapd [rdx+256], zmm26
// CHECK-MANUAL-NEXT:      vmovapd [rdx+320], zmm27
// CHECK-MANUAL-NEXT:      vmovapd [rdx+384], zmm28
// CHECK-MANUAL-NEXT:      vmovapd [rdx+448], zmm29
// CHECK-MANUAL-NEXT:      vmovapd [rdx+512], zmm30
// CHECK-MANUAL-NEXT:      vmovapd [rdx+576], zmm31
// CHECK-COMPXSMM-NEXT:    sub rdi, 1920
// CHECK-COMPXSMM-NEXT:    sub rsi, 128
// CHECK-MANUAL-NEXT:      add rdx, 128
// CHECK-LIBXSMM-NEXT:     sub rdi, 1920
// CHECK-LIBXSMM-NEXT:      cmp r10, 16
// CHECK-LIBXSMM-NEXT:      jl [[SCF_M_BODY]]
// CHECK-LIBXSMM-NEXT:     add rdx, 512
// CHECK-COMPXSMM-NEXT:    sub rdi, 128
// CHECK-MANUAL-NEXT:      add rsi, 640
// CHECK-LIBXSMM-NEXT:     sub rdi, 128
// CHECK-COMPXSMM-NEXT:    add rdx, 512
// CHECK-LIBXSMM-NEXT:      cmp r11, 5
// CHECK-LIBXSMM-NEXT:      jl [[SCF_N_BODY]]
// CHECK-LIBXSMM-NEXT:      mov rsp, rbp
// CHECK-LIBXSMM-NEXT:      pop rbp
// CHECK-LIBXSMM-NEXT:      pop rbp
// CHECK-MANUAL-NEXT:      ret

// CHECK:       builtin.module {
// CHECK-NEXT:    x86_func.func public @matmul(%0: !x86.reg64<rdi>, %1: !x86.reg64<rsi>, %2: !x86.reg64<rdx>) {
// CHECK-NEXT:      %3 = x86.get_register : !x86.reg64<rbp>
// CHECK-NEXT:      %4 = x86.get_register : !x86.reg64<rsp>
// CHECK-NEXT:      %5 = x86.s.push %4, %3 : (!x86.reg64<rsp>, !x86.reg64<rbp>) -> !x86.reg64<rsp>
// CHECK-NEXT:      %6 = x86.ds.mov %5 : (!x86.reg64<rsp>) -> !x86.reg64<rbp>
// CHECK-NEXT:      %7 = x86.ri.sub %5, 240 : (!x86.reg64<rsp>) -> !x86.reg64<rsp>
// CHECK-NEXT:      %8 = x86.di.mov -64 : () -> !x86.reg64<r10>
// CHECK-NEXT:      %9 = x86.rs.and %7, %8 : (!x86.reg64<rsp>, !x86.reg64<r10>) -> !x86.reg64<rsp>
// CHECK-NEXT:      %10 = x86.di.mov 0 : () -> !x86.reg64<r11>
// CHECK-NEXT:      x86.fallthrough ^bb1(%0 : !x86.reg64<rdi>, %1 : !x86.reg64<rsi>, %2 : !x86.reg64<rdx>, %6 : !x86.reg64<rbp>, %9 : !x86.reg64<rsp>, %10 : !x86.reg64<r11>)
// CHECK-NEXT:    ^bb1(%11: !x86.reg64<rdi>, %12: !x86.reg64<rsi>, %13: !x86.reg64<rdx>, %14: !x86.reg64<rbp>, %15: !x86.reg64<rsp>, %16: !x86.reg64<r11>):
// CHECK-NEXT:      x86.label "l33"
// CHECK-NEXT:      %17 = x86.ri.add %16, 5 : (!x86.reg64<r11>) -> !x86.reg64<r11>
// CHECK-NEXT:      %18 = x86.di.mov 0 : () -> !x86.reg64<r10>
// CHECK-NEXT:      x86.fallthrough ^bb2(%11 : !x86.reg64<rdi>, %12 : !x86.reg64<rsi>, %13 : !x86.reg64<rdx>, %14 : !x86.reg64<rbp>, %15 : !x86.reg64<rsp>, %17 : !x86.reg64<r11>, %18 : !x86.reg64<r10>)
// CHECK-NEXT:    ^bb2(%19: !x86.reg64<rdi>, %20: !x86.reg64<rsi>, %21: !x86.reg64<rdx>, %22: !x86.reg64<rbp>, %23: !x86.reg64<rsp>, %24: !x86.reg64<r11>, %25: !x86.reg64<r10>):
// CHECK-NEXT:      x86.label "l34"
// CHECK-NEXT:      %26 = x86.ri.add %25, 16 : (!x86.reg64<r10>) -> !x86.reg64<r10>
// CHECK-NEXT:      %27 = x86.dm.vmovapd [%21] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %28 = x86.dm.vmovapd [%21 + 64] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %29 = x86.dm.vmovapd [%21 + 128] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %30 = x86.dm.vmovapd [%21 + 192] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %31 = x86.dm.vmovapd [%21 + 256] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %32 = x86.dm.vmovapd [%21 + 320] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %33 = x86.dm.vmovapd [%21 + 384] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %34 = x86.dm.vmovapd [%21 + 448] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %35 = x86.dm.vmovapd [%21 + 512] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %36 = x86.dm.vmovapd [%21 + 576] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %37 = x86.dm.vmovapd [%19] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %38 = x86.dm.vmovapd [%19 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %39 = x86.dm.vbroadcastsd [%20] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %40 = x86.rss.vfmadd231pd %27, %39, %37 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %41 = x86.rss.vfmadd231pd %28, %39, %38 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %42 = x86.dm.vbroadcastsd [%20 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %43 = x86.rss.vfmadd231pd %29, %42, %37 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %44 = x86.rss.vfmadd231pd %30, %42, %38 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %45 = x86.dm.vbroadcastsd [%20 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %46 = x86.rss.vfmadd231pd %31, %45, %37 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %47 = x86.rss.vfmadd231pd %32, %45, %38 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %48 = x86.dm.vbroadcastsd [%20 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %49 = x86.rss.vfmadd231pd %33, %48, %37 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %50 = x86.rss.vfmadd231pd %34, %48, %38 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %51 = x86.dm.vbroadcastsd [%20 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %52 = x86.ri.add %20, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %53 = x86.ri.add %19, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %54 = x86.rss.vfmadd231pd %35, %51, %37 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %55 = x86.rss.vfmadd231pd %36, %51, %38 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %56 = x86.dm.vmovapd [%53] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %57 = x86.dm.vmovapd [%53 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %58 = x86.dm.vbroadcastsd [%52] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %59 = x86.rss.vfmadd231pd %40, %58, %56 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %60 = x86.rss.vfmadd231pd %41, %58, %57 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %61 = x86.dm.vbroadcastsd [%52 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %62 = x86.rss.vfmadd231pd %43, %61, %56 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %63 = x86.rss.vfmadd231pd %44, %61, %57 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %64 = x86.dm.vbroadcastsd [%52 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %65 = x86.rss.vfmadd231pd %46, %64, %56 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %66 = x86.rss.vfmadd231pd %47, %64, %57 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %67 = x86.dm.vbroadcastsd [%52 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %68 = x86.rss.vfmadd231pd %49, %67, %56 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %69 = x86.rss.vfmadd231pd %50, %67, %57 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %70 = x86.dm.vbroadcastsd [%52 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %71 = x86.ri.add %52, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %72 = x86.ri.add %53, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %73 = x86.rss.vfmadd231pd %54, %70, %56 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %74 = x86.rss.vfmadd231pd %55, %70, %57 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %75 = x86.dm.vmovapd [%72] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %76 = x86.dm.vmovapd [%72 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %77 = x86.dm.vbroadcastsd [%71] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %78 = x86.rss.vfmadd231pd %59, %77, %75 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %79 = x86.rss.vfmadd231pd %60, %77, %76 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %80 = x86.dm.vbroadcastsd [%71 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %81 = x86.rss.vfmadd231pd %62, %80, %75 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %82 = x86.rss.vfmadd231pd %63, %80, %76 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %83 = x86.dm.vbroadcastsd [%71 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %84 = x86.rss.vfmadd231pd %65, %83, %75 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %85 = x86.rss.vfmadd231pd %66, %83, %76 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %86 = x86.dm.vbroadcastsd [%71 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %87 = x86.rss.vfmadd231pd %68, %86, %75 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %88 = x86.rss.vfmadd231pd %69, %86, %76 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %89 = x86.dm.vbroadcastsd [%71 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %90 = x86.ri.add %71, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %91 = x86.ri.add %72, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %92 = x86.rss.vfmadd231pd %73, %89, %75 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %93 = x86.rss.vfmadd231pd %74, %89, %76 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %94 = x86.dm.vmovapd [%91] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %95 = x86.dm.vmovapd [%91 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %96 = x86.dm.vbroadcastsd [%90] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %97 = x86.rss.vfmadd231pd %78, %96, %94 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %98 = x86.rss.vfmadd231pd %79, %96, %95 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %99 = x86.dm.vbroadcastsd [%90 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %100 = x86.rss.vfmadd231pd %81, %99, %94 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %101 = x86.rss.vfmadd231pd %82, %99, %95 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %102 = x86.dm.vbroadcastsd [%90 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %103 = x86.rss.vfmadd231pd %84, %102, %94 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %104 = x86.rss.vfmadd231pd %85, %102, %95 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %105 = x86.dm.vbroadcastsd [%90 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %106 = x86.rss.vfmadd231pd %87, %105, %94 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %107 = x86.rss.vfmadd231pd %88, %105, %95 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %108 = x86.dm.vbroadcastsd [%90 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %109 = x86.ri.add %90, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %110 = x86.ri.add %91, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %111 = x86.rss.vfmadd231pd %92, %108, %94 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %112 = x86.rss.vfmadd231pd %93, %108, %95 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %113 = x86.dm.vmovapd [%110] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %114 = x86.dm.vmovapd [%110 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %115 = x86.dm.vbroadcastsd [%109] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %116 = x86.rss.vfmadd231pd %97, %115, %113 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %117 = x86.rss.vfmadd231pd %98, %115, %114 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %118 = x86.dm.vbroadcastsd [%109 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %119 = x86.rss.vfmadd231pd %100, %118, %113 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %120 = x86.rss.vfmadd231pd %101, %118, %114 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %121 = x86.dm.vbroadcastsd [%109 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %122 = x86.rss.vfmadd231pd %103, %121, %113 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %123 = x86.rss.vfmadd231pd %104, %121, %114 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %124 = x86.dm.vbroadcastsd [%109 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %125 = x86.rss.vfmadd231pd %106, %124, %113 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %126 = x86.rss.vfmadd231pd %107, %124, %114 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %127 = x86.dm.vbroadcastsd [%109 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %128 = x86.ri.add %109, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %129 = x86.ri.add %110, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %130 = x86.rss.vfmadd231pd %111, %127, %113 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %131 = x86.rss.vfmadd231pd %112, %127, %114 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %132 = x86.dm.vmovapd [%129] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %133 = x86.dm.vmovapd [%129 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %134 = x86.dm.vbroadcastsd [%128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %135 = x86.rss.vfmadd231pd %116, %134, %132 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %136 = x86.rss.vfmadd231pd %117, %134, %133 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %137 = x86.dm.vbroadcastsd [%128 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %138 = x86.rss.vfmadd231pd %119, %137, %132 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %139 = x86.rss.vfmadd231pd %120, %137, %133 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %140 = x86.dm.vbroadcastsd [%128 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %141 = x86.rss.vfmadd231pd %122, %140, %132 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %142 = x86.rss.vfmadd231pd %123, %140, %133 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %143 = x86.dm.vbroadcastsd [%128 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %144 = x86.rss.vfmadd231pd %125, %143, %132 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %145 = x86.rss.vfmadd231pd %126, %143, %133 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %146 = x86.dm.vbroadcastsd [%128 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %147 = x86.ri.add %128, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %148 = x86.ri.add %129, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %149 = x86.rss.vfmadd231pd %130, %146, %132 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %150 = x86.rss.vfmadd231pd %131, %146, %133 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %151 = x86.dm.vmovapd [%148] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %152 = x86.dm.vmovapd [%148 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %153 = x86.dm.vbroadcastsd [%147] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %154 = x86.rss.vfmadd231pd %135, %153, %151 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %155 = x86.rss.vfmadd231pd %136, %153, %152 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %156 = x86.dm.vbroadcastsd [%147 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %157 = x86.rss.vfmadd231pd %138, %156, %151 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %158 = x86.rss.vfmadd231pd %139, %156, %152 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %159 = x86.dm.vbroadcastsd [%147 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %160 = x86.rss.vfmadd231pd %141, %159, %151 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %161 = x86.rss.vfmadd231pd %142, %159, %152 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %162 = x86.dm.vbroadcastsd [%147 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %163 = x86.rss.vfmadd231pd %144, %162, %151 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %164 = x86.rss.vfmadd231pd %145, %162, %152 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %165 = x86.dm.vbroadcastsd [%147 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %166 = x86.ri.add %147, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %167 = x86.ri.add %148, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %168 = x86.rss.vfmadd231pd %149, %165, %151 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %169 = x86.rss.vfmadd231pd %150, %165, %152 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %170 = x86.dm.vmovapd [%167] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %171 = x86.dm.vmovapd [%167 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %172 = x86.dm.vbroadcastsd [%166] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %173 = x86.rss.vfmadd231pd %154, %172, %170 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %174 = x86.rss.vfmadd231pd %155, %172, %171 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %175 = x86.dm.vbroadcastsd [%166 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %176 = x86.rss.vfmadd231pd %157, %175, %170 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %177 = x86.rss.vfmadd231pd %158, %175, %171 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %178 = x86.dm.vbroadcastsd [%166 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %179 = x86.rss.vfmadd231pd %160, %178, %170 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %180 = x86.rss.vfmadd231pd %161, %178, %171 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %181 = x86.dm.vbroadcastsd [%166 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %182 = x86.rss.vfmadd231pd %163, %181, %170 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %183 = x86.rss.vfmadd231pd %164, %181, %171 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %184 = x86.dm.vbroadcastsd [%166 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %185 = x86.ri.add %166, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %186 = x86.ri.add %167, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %187 = x86.rss.vfmadd231pd %168, %184, %170 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %188 = x86.rss.vfmadd231pd %169, %184, %171 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %189 = x86.dm.vmovapd [%186] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %190 = x86.dm.vmovapd [%186 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %191 = x86.dm.vbroadcastsd [%185] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %192 = x86.rss.vfmadd231pd %173, %191, %189 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %193 = x86.rss.vfmadd231pd %174, %191, %190 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %194 = x86.dm.vbroadcastsd [%185 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %195 = x86.rss.vfmadd231pd %176, %194, %189 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %196 = x86.rss.vfmadd231pd %177, %194, %190 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %197 = x86.dm.vbroadcastsd [%185 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %198 = x86.rss.vfmadd231pd %179, %197, %189 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %199 = x86.rss.vfmadd231pd %180, %197, %190 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %200 = x86.dm.vbroadcastsd [%185 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %201 = x86.rss.vfmadd231pd %182, %200, %189 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %202 = x86.rss.vfmadd231pd %183, %200, %190 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %203 = x86.dm.vbroadcastsd [%185 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %204 = x86.ri.add %185, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %205 = x86.ri.add %186, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %206 = x86.rss.vfmadd231pd %187, %203, %189 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %207 = x86.rss.vfmadd231pd %188, %203, %190 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %208 = x86.dm.vmovapd [%205] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %209 = x86.dm.vmovapd [%205 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %210 = x86.dm.vbroadcastsd [%204] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %211 = x86.rss.vfmadd231pd %192, %210, %208 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %212 = x86.rss.vfmadd231pd %193, %210, %209 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %213 = x86.dm.vbroadcastsd [%204 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %214 = x86.rss.vfmadd231pd %195, %213, %208 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %215 = x86.rss.vfmadd231pd %196, %213, %209 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %216 = x86.dm.vbroadcastsd [%204 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %217 = x86.rss.vfmadd231pd %198, %216, %208 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %218 = x86.rss.vfmadd231pd %199, %216, %209 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %219 = x86.dm.vbroadcastsd [%204 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %220 = x86.rss.vfmadd231pd %201, %219, %208 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %221 = x86.rss.vfmadd231pd %202, %219, %209 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %222 = x86.dm.vbroadcastsd [%204 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %223 = x86.ri.add %204, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %224 = x86.ri.add %205, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %225 = x86.rss.vfmadd231pd %206, %222, %208 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %226 = x86.rss.vfmadd231pd %207, %222, %209 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %227 = x86.dm.vmovapd [%224] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %228 = x86.dm.vmovapd [%224 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %229 = x86.dm.vbroadcastsd [%223] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %230 = x86.rss.vfmadd231pd %211, %229, %227 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %231 = x86.rss.vfmadd231pd %212, %229, %228 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %232 = x86.dm.vbroadcastsd [%223 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %233 = x86.rss.vfmadd231pd %214, %232, %227 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %234 = x86.rss.vfmadd231pd %215, %232, %228 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %235 = x86.dm.vbroadcastsd [%223 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %236 = x86.rss.vfmadd231pd %217, %235, %227 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %237 = x86.rss.vfmadd231pd %218, %235, %228 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %238 = x86.dm.vbroadcastsd [%223 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %239 = x86.rss.vfmadd231pd %220, %238, %227 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %240 = x86.rss.vfmadd231pd %221, %238, %228 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %241 = x86.dm.vbroadcastsd [%223 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %242 = x86.ri.add %223, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %243 = x86.ri.add %224, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %244 = x86.rss.vfmadd231pd %225, %241, %227 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %245 = x86.rss.vfmadd231pd %226, %241, %228 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %246 = x86.dm.vmovapd [%243] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %247 = x86.dm.vmovapd [%243 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %248 = x86.dm.vbroadcastsd [%242] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %249 = x86.rss.vfmadd231pd %230, %248, %246 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %250 = x86.rss.vfmadd231pd %231, %248, %247 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %251 = x86.dm.vbroadcastsd [%242 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %252 = x86.rss.vfmadd231pd %233, %251, %246 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %253 = x86.rss.vfmadd231pd %234, %251, %247 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %254 = x86.dm.vbroadcastsd [%242 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %255 = x86.rss.vfmadd231pd %236, %254, %246 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %256 = x86.rss.vfmadd231pd %237, %254, %247 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %257 = x86.dm.vbroadcastsd [%242 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %258 = x86.rss.vfmadd231pd %239, %257, %246 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %259 = x86.rss.vfmadd231pd %240, %257, %247 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %260 = x86.dm.vbroadcastsd [%242 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %261 = x86.ri.add %242, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %262 = x86.ri.add %243, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %263 = x86.rss.vfmadd231pd %244, %260, %246 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %264 = x86.rss.vfmadd231pd %245, %260, %247 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %265 = x86.dm.vmovapd [%262] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %266 = x86.dm.vmovapd [%262 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %267 = x86.dm.vbroadcastsd [%261] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %268 = x86.rss.vfmadd231pd %249, %267, %265 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %269 = x86.rss.vfmadd231pd %250, %267, %266 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %270 = x86.dm.vbroadcastsd [%261 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %271 = x86.rss.vfmadd231pd %252, %270, %265 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %272 = x86.rss.vfmadd231pd %253, %270, %266 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %273 = x86.dm.vbroadcastsd [%261 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %274 = x86.rss.vfmadd231pd %255, %273, %265 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %275 = x86.rss.vfmadd231pd %256, %273, %266 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %276 = x86.dm.vbroadcastsd [%261 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %277 = x86.rss.vfmadd231pd %258, %276, %265 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %278 = x86.rss.vfmadd231pd %259, %276, %266 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %279 = x86.dm.vbroadcastsd [%261 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %280 = x86.ri.add %261, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %281 = x86.ri.add %262, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %282 = x86.rss.vfmadd231pd %263, %279, %265 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %283 = x86.rss.vfmadd231pd %264, %279, %266 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %284 = x86.dm.vmovapd [%281] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %285 = x86.dm.vmovapd [%281 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %286 = x86.dm.vbroadcastsd [%280] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %287 = x86.rss.vfmadd231pd %268, %286, %284 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %288 = x86.rss.vfmadd231pd %269, %286, %285 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %289 = x86.dm.vbroadcastsd [%280 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %290 = x86.rss.vfmadd231pd %271, %289, %284 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %291 = x86.rss.vfmadd231pd %272, %289, %285 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %292 = x86.dm.vbroadcastsd [%280 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %293 = x86.rss.vfmadd231pd %274, %292, %284 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %294 = x86.rss.vfmadd231pd %275, %292, %285 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %295 = x86.dm.vbroadcastsd [%280 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %296 = x86.rss.vfmadd231pd %277, %295, %284 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %297 = x86.rss.vfmadd231pd %278, %295, %285 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %298 = x86.dm.vbroadcastsd [%280 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %299 = x86.ri.add %280, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %300 = x86.ri.add %281, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %301 = x86.rss.vfmadd231pd %282, %298, %284 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %302 = x86.rss.vfmadd231pd %283, %298, %285 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %303 = x86.dm.vmovapd [%300] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %304 = x86.dm.vmovapd [%300 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %305 = x86.dm.vbroadcastsd [%299] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %306 = x86.rss.vfmadd231pd %287, %305, %303 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %307 = x86.rss.vfmadd231pd %288, %305, %304 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %308 = x86.dm.vbroadcastsd [%299 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %309 = x86.rss.vfmadd231pd %290, %308, %303 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %310 = x86.rss.vfmadd231pd %291, %308, %304 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %311 = x86.dm.vbroadcastsd [%299 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %312 = x86.rss.vfmadd231pd %293, %311, %303 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %313 = x86.rss.vfmadd231pd %294, %311, %304 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %314 = x86.dm.vbroadcastsd [%299 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %315 = x86.rss.vfmadd231pd %296, %314, %303 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %316 = x86.rss.vfmadd231pd %297, %314, %304 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %317 = x86.dm.vbroadcastsd [%299 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %318 = x86.ri.add %299, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %319 = x86.ri.add %300, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %320 = x86.rss.vfmadd231pd %301, %317, %303 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %321 = x86.rss.vfmadd231pd %302, %317, %304 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %322 = x86.dm.vmovapd [%319] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %323 = x86.dm.vmovapd [%319 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %324 = x86.dm.vbroadcastsd [%318] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %325 = x86.rss.vfmadd231pd %306, %324, %322 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %326 = x86.rss.vfmadd231pd %307, %324, %323 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %327 = x86.dm.vbroadcastsd [%318 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %328 = x86.rss.vfmadd231pd %309, %327, %322 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %329 = x86.rss.vfmadd231pd %310, %327, %323 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %330 = x86.dm.vbroadcastsd [%318 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %331 = x86.rss.vfmadd231pd %312, %330, %322 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %332 = x86.rss.vfmadd231pd %313, %330, %323 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %333 = x86.dm.vbroadcastsd [%318 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %334 = x86.rss.vfmadd231pd %315, %333, %322 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %335 = x86.rss.vfmadd231pd %316, %333, %323 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %336 = x86.dm.vbroadcastsd [%318 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %337 = x86.ri.add %318, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %338 = x86.ri.add %319, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %339 = x86.rss.vfmadd231pd %320, %336, %322 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %340 = x86.rss.vfmadd231pd %321, %336, %323 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %341 = x86.ri.sub %337, 128 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      x86.ms.vmovapd [%21], %325 : (!x86.reg64<rdx>, !x86.avx512reg<zmm22>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 64], %326 : (!x86.reg64<rdx>, !x86.avx512reg<zmm23>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 128], %328 : (!x86.reg64<rdx>, !x86.avx512reg<zmm24>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 192], %329 : (!x86.reg64<rdx>, !x86.avx512reg<zmm25>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 256], %331 : (!x86.reg64<rdx>, !x86.avx512reg<zmm26>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 320], %332 : (!x86.reg64<rdx>, !x86.avx512reg<zmm27>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 384], %334 : (!x86.reg64<rdx>, !x86.avx512reg<zmm28>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 448], %335 : (!x86.reg64<rdx>, !x86.avx512reg<zmm29>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 512], %339 : (!x86.reg64<rdx>, !x86.avx512reg<zmm30>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 576], %340 : (!x86.reg64<rdx>, !x86.avx512reg<zmm31>) -> ()
// CHECK-NEXT:      %342 = x86.ri.add %21, 128 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:      %343 = x86.ri.sub %338, 1920 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %344 = x86.si.cmp %26, 16 : (!x86.reg64<r10>) -> !x86.rflags<rflags>
// CHECK-NEXT:      x86.c.jl %344 : !x86.rflags<rflags>, ^bb2(%343 : !x86.reg64<rdi>, %341 : !x86.reg64<rsi>, %342 : !x86.reg64<rdx>, %22 : !x86.reg64<rbp>, %23 : !x86.reg64<rsp>, %24 : !x86.reg64<r11>, %26 : !x86.reg64<r10>), ^bb3(%343 : !x86.reg64<rdi>, %341 : !x86.reg64<rsi>, %342 : !x86.reg64<rdx>, %22 : !x86.reg64<rbp>, %23 : !x86.reg64<rsp>, %24 : !x86.reg64<r11>, %26 : !x86.reg64<r10>)
// CHECK-NEXT:    ^bb3(%345: !x86.reg64<rdi>, %346: !x86.reg64<rsi>, %347: !x86.reg64<rdx>, %348: !x86.reg64<rbp>, %349: !x86.reg64<rsp>, %350: !x86.reg64<r11>, %351: !x86.reg64<r10>):
// CHECK-NEXT:      %352 = x86.ri.add %347, 512 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:      %353 = x86.ri.add %346, 640 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %354 = x86.ri.sub %345, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %355 = x86.si.cmp %350, 5 : (!x86.reg64<r11>) -> !x86.rflags<rflags>
// CHECK-NEXT:      x86.c.jl %355 : !x86.rflags<rflags>, ^bb1(%354 : !x86.reg64<rdi>, %353 : !x86.reg64<rsi>, %352 : !x86.reg64<rdx>, %348 : !x86.reg64<rbp>, %349 : !x86.reg64<rsp>, %350 : !x86.reg64<r11>), ^bb4(%354 : !x86.reg64<rdi>, %353 : !x86.reg64<rsi>, %352 : !x86.reg64<rdx>, %348 : !x86.reg64<rbp>, %349 : !x86.reg64<rsp>, %350 : !x86.reg64<r11>)
// CHECK-NEXT:    ^bb4(%356: !x86.reg64<rdi>, %357: !x86.reg64<rsi>, %358: !x86.reg64<rdx>, %359: !x86.reg64<rbp>, %360: !x86.reg64<rsp>, %361: !x86.reg64<r11>):
// CHECK-NEXT:      %362 = x86.ds.mov %359 : (!x86.reg64<rbp>) -> !x86.reg64<rsp>
// CHECK-NEXT:      %363, %364 = x86.d.pop %362 : (!x86.reg64<rsp>) -> (!x86.reg64<rsp>, !x86.reg64<rbp>)
// CHECK-NEXT:      x86_func.ret
// CHECK-NEXT:    }
// CHECK-NEXT:  }
