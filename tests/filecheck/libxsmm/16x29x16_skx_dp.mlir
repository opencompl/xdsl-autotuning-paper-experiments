// RUN: libxsmm-gemm dense %t matmul 16 29 16 16 16 16 1 1 1 1 skx nopf DP && xdsl-opt -f mlir < %t | filecheck %s
// RUN: libxsmm-gemm dense %t matmul 16 29 16 16 16 16 1 1 1 1 skx nopf DP && xdsl-opt -f mlir < %t -p x86-prologue-epilogue-insertion -t x86-asm | filecheck %s --check-prefixes CHECK-MANUAL,CHECK-LIBXSMM
// RUN: compxsmm-gemm dense %t matmul 16 29 16 16 16 16 1 1 1 1 skx nopf DP && xdsl-opt -f mlir < %t -p COMPXSMM_MANUAL_REGALLOC_PIPELINE -t x86-asm | filecheck %s --check-prefixes CHECK-MANUAL,CHECK-COMPXSMM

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
// CHECK-MANUAL-NEXT:      mov r11, 0
// CHECK-MANUAL-NEXT:  [[SCF_N_BODY_0:^\S+]]:
// CHECK-MANUAL-NEXT:      add r11, 10
// CHECK-LIBXSMM-NEXT:      mov r10, 0
// CHECK-LIBXSMM-NEXT:  [[SCF_M_BODY_0:^\S+]]:
// CHECK-LIBXSMM-NEXT:      add r10, 16
// CHECK-MANUAL-NEXT:      vmovapd zmm12, [rdx]
// CHECK-MANUAL-NEXT:      vmovapd zmm13, [rdx+64]
// CHECK-MANUAL-NEXT:      vmovapd zmm14, [rdx+128]
// CHECK-MANUAL-NEXT:      vmovapd zmm15, [rdx+192]
// CHECK-MANUAL-NEXT:      vmovapd zmm16, [rdx+256]
// CHECK-MANUAL-NEXT:      vmovapd zmm17, [rdx+320]
// CHECK-MANUAL-NEXT:      vmovapd zmm18, [rdx+384]
// CHECK-MANUAL-NEXT:      vmovapd zmm19, [rdx+448]
// CHECK-MANUAL-NEXT:      vmovapd zmm20, [rdx+512]
// CHECK-MANUAL-NEXT:      vmovapd zmm21, [rdx+576]
// CHECK-MANUAL-NEXT:      vmovapd zmm22, [rdx+640]
// CHECK-MANUAL-NEXT:      vmovapd zmm23, [rdx+704]
// CHECK-MANUAL-NEXT:      vmovapd zmm24, [rdx+768]
// CHECK-MANUAL-NEXT:      vmovapd zmm25, [rdx+832]
// CHECK-MANUAL-NEXT:      vmovapd zmm26, [rdx+896]
// CHECK-MANUAL-NEXT:      vmovapd zmm27, [rdx+960]
// CHECK-MANUAL-NEXT:      vmovapd zmm28, [rdx+1024]
// CHECK-MANUAL-NEXT:      vmovapd zmm29, [rdx+1088]
// CHECK-MANUAL-NEXT:      vmovapd zmm30, [rdx+1152]
// CHECK-MANUAL-NEXT:      vmovapd zmm31, [rdx+1216]
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm12, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm13, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1152]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-LIBXSMM-NEXT:     sub rsi, 128
// CHECK-MANUAL-NEXT:      vmovapd [rdx], zmm12
// CHECK-MANUAL-NEXT:      vmovapd [rdx+64], zmm13
// CHECK-MANUAL-NEXT:      vmovapd [rdx+128], zmm14
// CHECK-MANUAL-NEXT:      vmovapd [rdx+192], zmm15
// CHECK-MANUAL-NEXT:      vmovapd [rdx+256], zmm16
// CHECK-MANUAL-NEXT:      vmovapd [rdx+320], zmm17
// CHECK-MANUAL-NEXT:      vmovapd [rdx+384], zmm18
// CHECK-MANUAL-NEXT:      vmovapd [rdx+448], zmm19
// CHECK-MANUAL-NEXT:      vmovapd [rdx+512], zmm20
// CHECK-MANUAL-NEXT:      vmovapd [rdx+576], zmm21
// CHECK-MANUAL-NEXT:      vmovapd [rdx+640], zmm22
// CHECK-MANUAL-NEXT:      vmovapd [rdx+704], zmm23
// CHECK-MANUAL-NEXT:      vmovapd [rdx+768], zmm24
// CHECK-MANUAL-NEXT:      vmovapd [rdx+832], zmm25
// CHECK-MANUAL-NEXT:      vmovapd [rdx+896], zmm26
// CHECK-MANUAL-NEXT:      vmovapd [rdx+960], zmm27
// CHECK-MANUAL-NEXT:      vmovapd [rdx+1024], zmm28
// CHECK-MANUAL-NEXT:      vmovapd [rdx+1088], zmm29
// CHECK-MANUAL-NEXT:      vmovapd [rdx+1152], zmm30
// CHECK-MANUAL-NEXT:      vmovapd [rdx+1216], zmm31
// CHECK-COMPXSMM-NEXT:    sub rdi, 1920
// CHECK-COMPXSMM-NEXT:    sub rsi, 128
// CHECK-MANUAL-NEXT:      add rdx, 128
// CHECK-LIBXSMM-NEXT:     sub rdi, 1920
// CHECK-LIBXSMM-NEXT:      cmp r10, 16
// CHECK-LIBXSMM-NEXT:      jl [[SCF_M_BODY_0]]
// CHECK-LIBXSMM-NEXT:     add rdx, 1152
// CHECK-COMPXSMM-NEXT:    sub rdi, 128
// CHECK-MANUAL-NEXT:      add rsi, 1280
// CHECK-LIBXSMM-NEXT:     sub rdi, 128
// CHECK-COMPXSMM-NEXT:    add rdx, 1152
// CHECK-MANUAL-NEXT:      cmp r11, 20
// CHECK-MANUAL-NEXT:      jl [[SCF_N_BODY_0]]
// CHECK-LIBXSMM-NEXT:     mov r11, 20
// CHECK-LIBXSMM-NEXT:  [[SCF_N_BODY_1:^\S+]]:
// CHECK-LIBXSMM-NEXT:      add r11, 9
// CHECK-LIBXSMM-NEXT:      mov r10, 0
// CHECK-LIBXSMM-NEXT:  [[SCF_M_BODY_1:^\S+]]:
// CHECK-LIBXSMM-NEXT:      add r10, 16
// CHECK-MANUAL-NEXT:      vmovapd zmm14, [rdx]
// CHECK-MANUAL-NEXT:      vmovapd zmm15, [rdx+64]
// CHECK-MANUAL-NEXT:      vmovapd zmm16, [rdx+128]
// CHECK-MANUAL-NEXT:      vmovapd zmm17, [rdx+192]
// CHECK-MANUAL-NEXT:      vmovapd zmm18, [rdx+256]
// CHECK-MANUAL-NEXT:      vmovapd zmm19, [rdx+320]
// CHECK-MANUAL-NEXT:      vmovapd zmm20, [rdx+384]
// CHECK-MANUAL-NEXT:      vmovapd zmm21, [rdx+448]
// CHECK-MANUAL-NEXT:      vmovapd zmm22, [rdx+512]
// CHECK-MANUAL-NEXT:      vmovapd zmm23, [rdx+576]
// CHECK-MANUAL-NEXT:      vmovapd zmm24, [rdx+640]
// CHECK-MANUAL-NEXT:      vmovapd zmm25, [rdx+704]
// CHECK-MANUAL-NEXT:      vmovapd zmm26, [rdx+768]
// CHECK-MANUAL-NEXT:      vmovapd zmm27, [rdx+832]
// CHECK-MANUAL-NEXT:      vmovapd zmm28, [rdx+896]
// CHECK-MANUAL-NEXT:      vmovapd zmm29, [rdx+960]
// CHECK-MANUAL-NEXT:      vmovapd zmm30, [rdx+1024]
// CHECK-MANUAL-NEXT:      vmovapd zmm31, [rdx+1088]
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vmovapd zmm1, [rdi]
// CHECK-MANUAL-NEXT:      vmovapd zmm2, [rdi+64]
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm14, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm15, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+128]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm16, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm17, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+256]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm18, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm19, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+384]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm20, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm21, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+512]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm22, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm23, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+640]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm24, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm25, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+768]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm26, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm27, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+896]
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm28, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm29, zmm0, zmm2
// CHECK-MANUAL-NEXT:      vbroadcastsd zmm0, [rsi+1024]
// CHECK-MANUAL-NEXT:      add rsi, 8
// CHECK-MANUAL-NEXT:      add rdi, 128
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm30, zmm0, zmm1
// CHECK-MANUAL-NEXT:      vfmadd231pd zmm31, zmm0, zmm2
// CHECK-LIBXSMM-NEXT:     sub rsi, 128
// CHECK-MANUAL-NEXT:      vmovapd [rdx], zmm14
// CHECK-MANUAL-NEXT:      vmovapd [rdx+64], zmm15
// CHECK-MANUAL-NEXT:      vmovapd [rdx+128], zmm16
// CHECK-MANUAL-NEXT:      vmovapd [rdx+192], zmm17
// CHECK-MANUAL-NEXT:      vmovapd [rdx+256], zmm18
// CHECK-MANUAL-NEXT:      vmovapd [rdx+320], zmm19
// CHECK-MANUAL-NEXT:      vmovapd [rdx+384], zmm20
// CHECK-MANUAL-NEXT:      vmovapd [rdx+448], zmm21
// CHECK-MANUAL-NEXT:      vmovapd [rdx+512], zmm22
// CHECK-MANUAL-NEXT:      vmovapd [rdx+576], zmm23
// CHECK-MANUAL-NEXT:      vmovapd [rdx+640], zmm24
// CHECK-MANUAL-NEXT:      vmovapd [rdx+704], zmm25
// CHECK-MANUAL-NEXT:      vmovapd [rdx+768], zmm26
// CHECK-MANUAL-NEXT:      vmovapd [rdx+832], zmm27
// CHECK-MANUAL-NEXT:      vmovapd [rdx+896], zmm28
// CHECK-MANUAL-NEXT:      vmovapd [rdx+960], zmm29
// CHECK-MANUAL-NEXT:      vmovapd [rdx+1024], zmm30
// CHECK-MANUAL-NEXT:      vmovapd [rdx+1088], zmm31
// CHECK-COMPXSMM-NEXT:    sub rdi, 1920
// CHECK-COMPXSMM-NEXT:    sub rsi, 128
// CHECK-MANUAL-NEXT:      add rdx, 128
// CHECK-LIBXSMM-NEXT:     sub rdi, 1920
// CHECK-LIBXSMM-NEXT:      cmp r10, 16
// CHECK-LIBXSMM-NEXT:      jl [[SCF_M_BODY_1]]
// CHECK-LIBXSMM-NEXT:     add rdx, 1024
// CHECK-COMPXSMM-NEXT:    sub rdi, 128
// CHECK-MANUAL-NEXT:      add rsi, 1152
// CHECK-LIBXSMM-NEXT:     sub rdi, 128
// CHECK-COMPXSMM-NEXT:    add rdx, 1024
// CHECK-LIBXSMM-NEXT:     cmp r11, 29
// CHECK-LIBXSMM-NEXT:      jl [[SCF_N_BODY_1]]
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
// CHECK-NEXT:      %17 = x86.ri.add %16, 10 : (!x86.reg64<r11>) -> !x86.reg64<r11>
// CHECK-NEXT:      %18 = x86.di.mov 0 : () -> !x86.reg64<r10>
// CHECK-NEXT:      x86.fallthrough ^bb2(%11 : !x86.reg64<rdi>, %12 : !x86.reg64<rsi>, %13 : !x86.reg64<rdx>, %14 : !x86.reg64<rbp>, %15 : !x86.reg64<rsp>, %17 : !x86.reg64<r11>, %18 : !x86.reg64<r10>)
// CHECK-NEXT:    ^bb2(%19: !x86.reg64<rdi>, %20: !x86.reg64<rsi>, %21: !x86.reg64<rdx>, %22: !x86.reg64<rbp>, %23: !x86.reg64<rsp>, %24: !x86.reg64<r11>, %25: !x86.reg64<r10>):
// CHECK-NEXT:      x86.label "l34"
// CHECK-NEXT:      %26 = x86.ri.add %25, 16 : (!x86.reg64<r10>) -> !x86.reg64<r10>
// CHECK-NEXT:      %27 = x86.dm.vmovapd [%21] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %28 = x86.dm.vmovapd [%21 + 64] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %29 = x86.dm.vmovapd [%21 + 128] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %30 = x86.dm.vmovapd [%21 + 192] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %31 = x86.dm.vmovapd [%21 + 256] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %32 = x86.dm.vmovapd [%21 + 320] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %33 = x86.dm.vmovapd [%21 + 384] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %34 = x86.dm.vmovapd [%21 + 448] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %35 = x86.dm.vmovapd [%21 + 512] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %36 = x86.dm.vmovapd [%21 + 576] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %37 = x86.dm.vmovapd [%21 + 640] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %38 = x86.dm.vmovapd [%21 + 704] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %39 = x86.dm.vmovapd [%21 + 768] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %40 = x86.dm.vmovapd [%21 + 832] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %41 = x86.dm.vmovapd [%21 + 896] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %42 = x86.dm.vmovapd [%21 + 960] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %43 = x86.dm.vmovapd [%21 + 1024] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %44 = x86.dm.vmovapd [%21 + 1088] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %45 = x86.dm.vmovapd [%21 + 1152] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %46 = x86.dm.vmovapd [%21 + 1216] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %47 = x86.dm.vmovapd [%19] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %48 = x86.dm.vmovapd [%19 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %49 = x86.dm.vbroadcastsd [%20] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %50 = x86.rss.vfmadd231pd %27, %49, %47 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %51 = x86.rss.vfmadd231pd %28, %49, %48 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %52 = x86.dm.vbroadcastsd [%20 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %53 = x86.rss.vfmadd231pd %29, %52, %47 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %54 = x86.rss.vfmadd231pd %30, %52, %48 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %55 = x86.dm.vbroadcastsd [%20 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %56 = x86.rss.vfmadd231pd %31, %55, %47 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %57 = x86.rss.vfmadd231pd %32, %55, %48 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %58 = x86.dm.vbroadcastsd [%20 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %59 = x86.rss.vfmadd231pd %33, %58, %47 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %60 = x86.rss.vfmadd231pd %34, %58, %48 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %61 = x86.dm.vbroadcastsd [%20 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %62 = x86.rss.vfmadd231pd %35, %61, %47 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %63 = x86.rss.vfmadd231pd %36, %61, %48 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %64 = x86.dm.vbroadcastsd [%20 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %65 = x86.rss.vfmadd231pd %37, %64, %47 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %66 = x86.rss.vfmadd231pd %38, %64, %48 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %67 = x86.dm.vbroadcastsd [%20 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %68 = x86.rss.vfmadd231pd %39, %67, %47 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %69 = x86.rss.vfmadd231pd %40, %67, %48 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %70 = x86.dm.vbroadcastsd [%20 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %71 = x86.rss.vfmadd231pd %41, %70, %47 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %72 = x86.rss.vfmadd231pd %42, %70, %48 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %73 = x86.dm.vbroadcastsd [%20 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %74 = x86.rss.vfmadd231pd %43, %73, %47 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %75 = x86.rss.vfmadd231pd %44, %73, %48 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %76 = x86.dm.vbroadcastsd [%20 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %77 = x86.ri.add %20, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %78 = x86.ri.add %19, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %79 = x86.rss.vfmadd231pd %45, %76, %47 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %80 = x86.rss.vfmadd231pd %46, %76, %48 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %81 = x86.dm.vmovapd [%78] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %82 = x86.dm.vmovapd [%78 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %83 = x86.dm.vbroadcastsd [%77] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %84 = x86.rss.vfmadd231pd %50, %83, %81 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %85 = x86.rss.vfmadd231pd %51, %83, %82 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %86 = x86.dm.vbroadcastsd [%77 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %87 = x86.rss.vfmadd231pd %53, %86, %81 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %88 = x86.rss.vfmadd231pd %54, %86, %82 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %89 = x86.dm.vbroadcastsd [%77 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %90 = x86.rss.vfmadd231pd %56, %89, %81 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %91 = x86.rss.vfmadd231pd %57, %89, %82 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %92 = x86.dm.vbroadcastsd [%77 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %93 = x86.rss.vfmadd231pd %59, %92, %81 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %94 = x86.rss.vfmadd231pd %60, %92, %82 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %95 = x86.dm.vbroadcastsd [%77 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %96 = x86.rss.vfmadd231pd %62, %95, %81 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %97 = x86.rss.vfmadd231pd %63, %95, %82 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %98 = x86.dm.vbroadcastsd [%77 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %99 = x86.rss.vfmadd231pd %65, %98, %81 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %100 = x86.rss.vfmadd231pd %66, %98, %82 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %101 = x86.dm.vbroadcastsd [%77 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %102 = x86.rss.vfmadd231pd %68, %101, %81 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %103 = x86.rss.vfmadd231pd %69, %101, %82 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %104 = x86.dm.vbroadcastsd [%77 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %105 = x86.rss.vfmadd231pd %71, %104, %81 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %106 = x86.rss.vfmadd231pd %72, %104, %82 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %107 = x86.dm.vbroadcastsd [%77 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %108 = x86.rss.vfmadd231pd %74, %107, %81 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %109 = x86.rss.vfmadd231pd %75, %107, %82 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %110 = x86.dm.vbroadcastsd [%77 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %111 = x86.ri.add %77, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %112 = x86.ri.add %78, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %113 = x86.rss.vfmadd231pd %79, %110, %81 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %114 = x86.rss.vfmadd231pd %80, %110, %82 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %115 = x86.dm.vmovapd [%112] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %116 = x86.dm.vmovapd [%112 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %117 = x86.dm.vbroadcastsd [%111] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %118 = x86.rss.vfmadd231pd %84, %117, %115 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %119 = x86.rss.vfmadd231pd %85, %117, %116 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %120 = x86.dm.vbroadcastsd [%111 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %121 = x86.rss.vfmadd231pd %87, %120, %115 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %122 = x86.rss.vfmadd231pd %88, %120, %116 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %123 = x86.dm.vbroadcastsd [%111 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %124 = x86.rss.vfmadd231pd %90, %123, %115 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %125 = x86.rss.vfmadd231pd %91, %123, %116 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %126 = x86.dm.vbroadcastsd [%111 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %127 = x86.rss.vfmadd231pd %93, %126, %115 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %128 = x86.rss.vfmadd231pd %94, %126, %116 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %129 = x86.dm.vbroadcastsd [%111 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %130 = x86.rss.vfmadd231pd %96, %129, %115 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %131 = x86.rss.vfmadd231pd %97, %129, %116 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %132 = x86.dm.vbroadcastsd [%111 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %133 = x86.rss.vfmadd231pd %99, %132, %115 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %134 = x86.rss.vfmadd231pd %100, %132, %116 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %135 = x86.dm.vbroadcastsd [%111 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %136 = x86.rss.vfmadd231pd %102, %135, %115 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %137 = x86.rss.vfmadd231pd %103, %135, %116 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %138 = x86.dm.vbroadcastsd [%111 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %139 = x86.rss.vfmadd231pd %105, %138, %115 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %140 = x86.rss.vfmadd231pd %106, %138, %116 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %141 = x86.dm.vbroadcastsd [%111 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %142 = x86.rss.vfmadd231pd %108, %141, %115 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %143 = x86.rss.vfmadd231pd %109, %141, %116 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %144 = x86.dm.vbroadcastsd [%111 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %145 = x86.ri.add %111, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %146 = x86.ri.add %112, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %147 = x86.rss.vfmadd231pd %113, %144, %115 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %148 = x86.rss.vfmadd231pd %114, %144, %116 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %149 = x86.dm.vmovapd [%146] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %150 = x86.dm.vmovapd [%146 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %151 = x86.dm.vbroadcastsd [%145] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %152 = x86.rss.vfmadd231pd %118, %151, %149 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %153 = x86.rss.vfmadd231pd %119, %151, %150 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %154 = x86.dm.vbroadcastsd [%145 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %155 = x86.rss.vfmadd231pd %121, %154, %149 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %156 = x86.rss.vfmadd231pd %122, %154, %150 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %157 = x86.dm.vbroadcastsd [%145 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %158 = x86.rss.vfmadd231pd %124, %157, %149 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %159 = x86.rss.vfmadd231pd %125, %157, %150 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %160 = x86.dm.vbroadcastsd [%145 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %161 = x86.rss.vfmadd231pd %127, %160, %149 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %162 = x86.rss.vfmadd231pd %128, %160, %150 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %163 = x86.dm.vbroadcastsd [%145 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %164 = x86.rss.vfmadd231pd %130, %163, %149 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %165 = x86.rss.vfmadd231pd %131, %163, %150 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %166 = x86.dm.vbroadcastsd [%145 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %167 = x86.rss.vfmadd231pd %133, %166, %149 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %168 = x86.rss.vfmadd231pd %134, %166, %150 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %169 = x86.dm.vbroadcastsd [%145 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %170 = x86.rss.vfmadd231pd %136, %169, %149 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %171 = x86.rss.vfmadd231pd %137, %169, %150 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %172 = x86.dm.vbroadcastsd [%145 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %173 = x86.rss.vfmadd231pd %139, %172, %149 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %174 = x86.rss.vfmadd231pd %140, %172, %150 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %175 = x86.dm.vbroadcastsd [%145 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %176 = x86.rss.vfmadd231pd %142, %175, %149 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %177 = x86.rss.vfmadd231pd %143, %175, %150 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %178 = x86.dm.vbroadcastsd [%145 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %179 = x86.ri.add %145, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %180 = x86.ri.add %146, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %181 = x86.rss.vfmadd231pd %147, %178, %149 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %182 = x86.rss.vfmadd231pd %148, %178, %150 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %183 = x86.dm.vmovapd [%180] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %184 = x86.dm.vmovapd [%180 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %185 = x86.dm.vbroadcastsd [%179] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %186 = x86.rss.vfmadd231pd %152, %185, %183 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %187 = x86.rss.vfmadd231pd %153, %185, %184 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %188 = x86.dm.vbroadcastsd [%179 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %189 = x86.rss.vfmadd231pd %155, %188, %183 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %190 = x86.rss.vfmadd231pd %156, %188, %184 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %191 = x86.dm.vbroadcastsd [%179 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %192 = x86.rss.vfmadd231pd %158, %191, %183 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %193 = x86.rss.vfmadd231pd %159, %191, %184 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %194 = x86.dm.vbroadcastsd [%179 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %195 = x86.rss.vfmadd231pd %161, %194, %183 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %196 = x86.rss.vfmadd231pd %162, %194, %184 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %197 = x86.dm.vbroadcastsd [%179 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %198 = x86.rss.vfmadd231pd %164, %197, %183 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %199 = x86.rss.vfmadd231pd %165, %197, %184 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %200 = x86.dm.vbroadcastsd [%179 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %201 = x86.rss.vfmadd231pd %167, %200, %183 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %202 = x86.rss.vfmadd231pd %168, %200, %184 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %203 = x86.dm.vbroadcastsd [%179 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %204 = x86.rss.vfmadd231pd %170, %203, %183 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %205 = x86.rss.vfmadd231pd %171, %203, %184 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %206 = x86.dm.vbroadcastsd [%179 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %207 = x86.rss.vfmadd231pd %173, %206, %183 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %208 = x86.rss.vfmadd231pd %174, %206, %184 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %209 = x86.dm.vbroadcastsd [%179 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %210 = x86.rss.vfmadd231pd %176, %209, %183 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %211 = x86.rss.vfmadd231pd %177, %209, %184 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %212 = x86.dm.vbroadcastsd [%179 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %213 = x86.ri.add %179, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %214 = x86.ri.add %180, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %215 = x86.rss.vfmadd231pd %181, %212, %183 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %216 = x86.rss.vfmadd231pd %182, %212, %184 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %217 = x86.dm.vmovapd [%214] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %218 = x86.dm.vmovapd [%214 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %219 = x86.dm.vbroadcastsd [%213] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %220 = x86.rss.vfmadd231pd %186, %219, %217 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %221 = x86.rss.vfmadd231pd %187, %219, %218 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %222 = x86.dm.vbroadcastsd [%213 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %223 = x86.rss.vfmadd231pd %189, %222, %217 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %224 = x86.rss.vfmadd231pd %190, %222, %218 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %225 = x86.dm.vbroadcastsd [%213 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %226 = x86.rss.vfmadd231pd %192, %225, %217 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %227 = x86.rss.vfmadd231pd %193, %225, %218 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %228 = x86.dm.vbroadcastsd [%213 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %229 = x86.rss.vfmadd231pd %195, %228, %217 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %230 = x86.rss.vfmadd231pd %196, %228, %218 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %231 = x86.dm.vbroadcastsd [%213 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %232 = x86.rss.vfmadd231pd %198, %231, %217 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %233 = x86.rss.vfmadd231pd %199, %231, %218 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %234 = x86.dm.vbroadcastsd [%213 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %235 = x86.rss.vfmadd231pd %201, %234, %217 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %236 = x86.rss.vfmadd231pd %202, %234, %218 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %237 = x86.dm.vbroadcastsd [%213 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %238 = x86.rss.vfmadd231pd %204, %237, %217 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %239 = x86.rss.vfmadd231pd %205, %237, %218 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %240 = x86.dm.vbroadcastsd [%213 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %241 = x86.rss.vfmadd231pd %207, %240, %217 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %242 = x86.rss.vfmadd231pd %208, %240, %218 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %243 = x86.dm.vbroadcastsd [%213 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %244 = x86.rss.vfmadd231pd %210, %243, %217 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %245 = x86.rss.vfmadd231pd %211, %243, %218 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %246 = x86.dm.vbroadcastsd [%213 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %247 = x86.ri.add %213, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %248 = x86.ri.add %214, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %249 = x86.rss.vfmadd231pd %215, %246, %217 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %250 = x86.rss.vfmadd231pd %216, %246, %218 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %251 = x86.dm.vmovapd [%248] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %252 = x86.dm.vmovapd [%248 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %253 = x86.dm.vbroadcastsd [%247] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %254 = x86.rss.vfmadd231pd %220, %253, %251 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %255 = x86.rss.vfmadd231pd %221, %253, %252 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %256 = x86.dm.vbroadcastsd [%247 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %257 = x86.rss.vfmadd231pd %223, %256, %251 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %258 = x86.rss.vfmadd231pd %224, %256, %252 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %259 = x86.dm.vbroadcastsd [%247 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %260 = x86.rss.vfmadd231pd %226, %259, %251 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %261 = x86.rss.vfmadd231pd %227, %259, %252 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %262 = x86.dm.vbroadcastsd [%247 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %263 = x86.rss.vfmadd231pd %229, %262, %251 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %264 = x86.rss.vfmadd231pd %230, %262, %252 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %265 = x86.dm.vbroadcastsd [%247 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %266 = x86.rss.vfmadd231pd %232, %265, %251 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %267 = x86.rss.vfmadd231pd %233, %265, %252 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %268 = x86.dm.vbroadcastsd [%247 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %269 = x86.rss.vfmadd231pd %235, %268, %251 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %270 = x86.rss.vfmadd231pd %236, %268, %252 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %271 = x86.dm.vbroadcastsd [%247 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %272 = x86.rss.vfmadd231pd %238, %271, %251 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %273 = x86.rss.vfmadd231pd %239, %271, %252 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %274 = x86.dm.vbroadcastsd [%247 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %275 = x86.rss.vfmadd231pd %241, %274, %251 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %276 = x86.rss.vfmadd231pd %242, %274, %252 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %277 = x86.dm.vbroadcastsd [%247 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %278 = x86.rss.vfmadd231pd %244, %277, %251 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %279 = x86.rss.vfmadd231pd %245, %277, %252 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %280 = x86.dm.vbroadcastsd [%247 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %281 = x86.ri.add %247, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %282 = x86.ri.add %248, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %283 = x86.rss.vfmadd231pd %249, %280, %251 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %284 = x86.rss.vfmadd231pd %250, %280, %252 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %285 = x86.dm.vmovapd [%282] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %286 = x86.dm.vmovapd [%282 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %287 = x86.dm.vbroadcastsd [%281] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %288 = x86.rss.vfmadd231pd %254, %287, %285 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %289 = x86.rss.vfmadd231pd %255, %287, %286 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %290 = x86.dm.vbroadcastsd [%281 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %291 = x86.rss.vfmadd231pd %257, %290, %285 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %292 = x86.rss.vfmadd231pd %258, %290, %286 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %293 = x86.dm.vbroadcastsd [%281 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %294 = x86.rss.vfmadd231pd %260, %293, %285 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %295 = x86.rss.vfmadd231pd %261, %293, %286 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %296 = x86.dm.vbroadcastsd [%281 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %297 = x86.rss.vfmadd231pd %263, %296, %285 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %298 = x86.rss.vfmadd231pd %264, %296, %286 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %299 = x86.dm.vbroadcastsd [%281 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %300 = x86.rss.vfmadd231pd %266, %299, %285 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %301 = x86.rss.vfmadd231pd %267, %299, %286 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %302 = x86.dm.vbroadcastsd [%281 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %303 = x86.rss.vfmadd231pd %269, %302, %285 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %304 = x86.rss.vfmadd231pd %270, %302, %286 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %305 = x86.dm.vbroadcastsd [%281 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %306 = x86.rss.vfmadd231pd %272, %305, %285 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %307 = x86.rss.vfmadd231pd %273, %305, %286 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %308 = x86.dm.vbroadcastsd [%281 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %309 = x86.rss.vfmadd231pd %275, %308, %285 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %310 = x86.rss.vfmadd231pd %276, %308, %286 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %311 = x86.dm.vbroadcastsd [%281 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %312 = x86.rss.vfmadd231pd %278, %311, %285 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %313 = x86.rss.vfmadd231pd %279, %311, %286 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %314 = x86.dm.vbroadcastsd [%281 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %315 = x86.ri.add %281, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %316 = x86.ri.add %282, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %317 = x86.rss.vfmadd231pd %283, %314, %285 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %318 = x86.rss.vfmadd231pd %284, %314, %286 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %319 = x86.dm.vmovapd [%316] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %320 = x86.dm.vmovapd [%316 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %321 = x86.dm.vbroadcastsd [%315] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %322 = x86.rss.vfmadd231pd %288, %321, %319 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %323 = x86.rss.vfmadd231pd %289, %321, %320 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %324 = x86.dm.vbroadcastsd [%315 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %325 = x86.rss.vfmadd231pd %291, %324, %319 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %326 = x86.rss.vfmadd231pd %292, %324, %320 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %327 = x86.dm.vbroadcastsd [%315 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %328 = x86.rss.vfmadd231pd %294, %327, %319 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %329 = x86.rss.vfmadd231pd %295, %327, %320 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %330 = x86.dm.vbroadcastsd [%315 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %331 = x86.rss.vfmadd231pd %297, %330, %319 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %332 = x86.rss.vfmadd231pd %298, %330, %320 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %333 = x86.dm.vbroadcastsd [%315 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %334 = x86.rss.vfmadd231pd %300, %333, %319 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %335 = x86.rss.vfmadd231pd %301, %333, %320 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %336 = x86.dm.vbroadcastsd [%315 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %337 = x86.rss.vfmadd231pd %303, %336, %319 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %338 = x86.rss.vfmadd231pd %304, %336, %320 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %339 = x86.dm.vbroadcastsd [%315 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %340 = x86.rss.vfmadd231pd %306, %339, %319 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %341 = x86.rss.vfmadd231pd %307, %339, %320 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %342 = x86.dm.vbroadcastsd [%315 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %343 = x86.rss.vfmadd231pd %309, %342, %319 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %344 = x86.rss.vfmadd231pd %310, %342, %320 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %345 = x86.dm.vbroadcastsd [%315 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %346 = x86.rss.vfmadd231pd %312, %345, %319 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %347 = x86.rss.vfmadd231pd %313, %345, %320 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %348 = x86.dm.vbroadcastsd [%315 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %349 = x86.ri.add %315, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %350 = x86.ri.add %316, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %351 = x86.rss.vfmadd231pd %317, %348, %319 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %352 = x86.rss.vfmadd231pd %318, %348, %320 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %353 = x86.dm.vmovapd [%350] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %354 = x86.dm.vmovapd [%350 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %355 = x86.dm.vbroadcastsd [%349] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %356 = x86.rss.vfmadd231pd %322, %355, %353 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %357 = x86.rss.vfmadd231pd %323, %355, %354 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %358 = x86.dm.vbroadcastsd [%349 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %359 = x86.rss.vfmadd231pd %325, %358, %353 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %360 = x86.rss.vfmadd231pd %326, %358, %354 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %361 = x86.dm.vbroadcastsd [%349 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %362 = x86.rss.vfmadd231pd %328, %361, %353 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %363 = x86.rss.vfmadd231pd %329, %361, %354 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %364 = x86.dm.vbroadcastsd [%349 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %365 = x86.rss.vfmadd231pd %331, %364, %353 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %366 = x86.rss.vfmadd231pd %332, %364, %354 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %367 = x86.dm.vbroadcastsd [%349 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %368 = x86.rss.vfmadd231pd %334, %367, %353 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %369 = x86.rss.vfmadd231pd %335, %367, %354 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %370 = x86.dm.vbroadcastsd [%349 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %371 = x86.rss.vfmadd231pd %337, %370, %353 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %372 = x86.rss.vfmadd231pd %338, %370, %354 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %373 = x86.dm.vbroadcastsd [%349 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %374 = x86.rss.vfmadd231pd %340, %373, %353 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %375 = x86.rss.vfmadd231pd %341, %373, %354 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %376 = x86.dm.vbroadcastsd [%349 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %377 = x86.rss.vfmadd231pd %343, %376, %353 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %378 = x86.rss.vfmadd231pd %344, %376, %354 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %379 = x86.dm.vbroadcastsd [%349 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %380 = x86.rss.vfmadd231pd %346, %379, %353 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %381 = x86.rss.vfmadd231pd %347, %379, %354 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %382 = x86.dm.vbroadcastsd [%349 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %383 = x86.ri.add %349, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %384 = x86.ri.add %350, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %385 = x86.rss.vfmadd231pd %351, %382, %353 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %386 = x86.rss.vfmadd231pd %352, %382, %354 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %387 = x86.dm.vmovapd [%384] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %388 = x86.dm.vmovapd [%384 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %389 = x86.dm.vbroadcastsd [%383] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %390 = x86.rss.vfmadd231pd %356, %389, %387 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %391 = x86.rss.vfmadd231pd %357, %389, %388 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %392 = x86.dm.vbroadcastsd [%383 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %393 = x86.rss.vfmadd231pd %359, %392, %387 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %394 = x86.rss.vfmadd231pd %360, %392, %388 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %395 = x86.dm.vbroadcastsd [%383 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %396 = x86.rss.vfmadd231pd %362, %395, %387 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %397 = x86.rss.vfmadd231pd %363, %395, %388 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %398 = x86.dm.vbroadcastsd [%383 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %399 = x86.rss.vfmadd231pd %365, %398, %387 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %400 = x86.rss.vfmadd231pd %366, %398, %388 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %401 = x86.dm.vbroadcastsd [%383 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %402 = x86.rss.vfmadd231pd %368, %401, %387 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %403 = x86.rss.vfmadd231pd %369, %401, %388 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %404 = x86.dm.vbroadcastsd [%383 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %405 = x86.rss.vfmadd231pd %371, %404, %387 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %406 = x86.rss.vfmadd231pd %372, %404, %388 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %407 = x86.dm.vbroadcastsd [%383 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %408 = x86.rss.vfmadd231pd %374, %407, %387 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %409 = x86.rss.vfmadd231pd %375, %407, %388 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %410 = x86.dm.vbroadcastsd [%383 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %411 = x86.rss.vfmadd231pd %377, %410, %387 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %412 = x86.rss.vfmadd231pd %378, %410, %388 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %413 = x86.dm.vbroadcastsd [%383 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %414 = x86.rss.vfmadd231pd %380, %413, %387 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %415 = x86.rss.vfmadd231pd %381, %413, %388 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %416 = x86.dm.vbroadcastsd [%383 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %417 = x86.ri.add %383, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %418 = x86.ri.add %384, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %419 = x86.rss.vfmadd231pd %385, %416, %387 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %420 = x86.rss.vfmadd231pd %386, %416, %388 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %421 = x86.dm.vmovapd [%418] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %422 = x86.dm.vmovapd [%418 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %423 = x86.dm.vbroadcastsd [%417] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %424 = x86.rss.vfmadd231pd %390, %423, %421 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %425 = x86.rss.vfmadd231pd %391, %423, %422 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %426 = x86.dm.vbroadcastsd [%417 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %427 = x86.rss.vfmadd231pd %393, %426, %421 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %428 = x86.rss.vfmadd231pd %394, %426, %422 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %429 = x86.dm.vbroadcastsd [%417 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %430 = x86.rss.vfmadd231pd %396, %429, %421 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %431 = x86.rss.vfmadd231pd %397, %429, %422 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %432 = x86.dm.vbroadcastsd [%417 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %433 = x86.rss.vfmadd231pd %399, %432, %421 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %434 = x86.rss.vfmadd231pd %400, %432, %422 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %435 = x86.dm.vbroadcastsd [%417 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %436 = x86.rss.vfmadd231pd %402, %435, %421 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %437 = x86.rss.vfmadd231pd %403, %435, %422 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %438 = x86.dm.vbroadcastsd [%417 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %439 = x86.rss.vfmadd231pd %405, %438, %421 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %440 = x86.rss.vfmadd231pd %406, %438, %422 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %441 = x86.dm.vbroadcastsd [%417 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %442 = x86.rss.vfmadd231pd %408, %441, %421 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %443 = x86.rss.vfmadd231pd %409, %441, %422 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %444 = x86.dm.vbroadcastsd [%417 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %445 = x86.rss.vfmadd231pd %411, %444, %421 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %446 = x86.rss.vfmadd231pd %412, %444, %422 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %447 = x86.dm.vbroadcastsd [%417 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %448 = x86.rss.vfmadd231pd %414, %447, %421 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %449 = x86.rss.vfmadd231pd %415, %447, %422 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %450 = x86.dm.vbroadcastsd [%417 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %451 = x86.ri.add %417, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %452 = x86.ri.add %418, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %453 = x86.rss.vfmadd231pd %419, %450, %421 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %454 = x86.rss.vfmadd231pd %420, %450, %422 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %455 = x86.dm.vmovapd [%452] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %456 = x86.dm.vmovapd [%452 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %457 = x86.dm.vbroadcastsd [%451] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %458 = x86.rss.vfmadd231pd %424, %457, %455 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %459 = x86.rss.vfmadd231pd %425, %457, %456 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %460 = x86.dm.vbroadcastsd [%451 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %461 = x86.rss.vfmadd231pd %427, %460, %455 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %462 = x86.rss.vfmadd231pd %428, %460, %456 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %463 = x86.dm.vbroadcastsd [%451 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %464 = x86.rss.vfmadd231pd %430, %463, %455 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %465 = x86.rss.vfmadd231pd %431, %463, %456 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %466 = x86.dm.vbroadcastsd [%451 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %467 = x86.rss.vfmadd231pd %433, %466, %455 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %468 = x86.rss.vfmadd231pd %434, %466, %456 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %469 = x86.dm.vbroadcastsd [%451 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %470 = x86.rss.vfmadd231pd %436, %469, %455 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %471 = x86.rss.vfmadd231pd %437, %469, %456 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %472 = x86.dm.vbroadcastsd [%451 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %473 = x86.rss.vfmadd231pd %439, %472, %455 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %474 = x86.rss.vfmadd231pd %440, %472, %456 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %475 = x86.dm.vbroadcastsd [%451 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %476 = x86.rss.vfmadd231pd %442, %475, %455 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %477 = x86.rss.vfmadd231pd %443, %475, %456 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %478 = x86.dm.vbroadcastsd [%451 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %479 = x86.rss.vfmadd231pd %445, %478, %455 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %480 = x86.rss.vfmadd231pd %446, %478, %456 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %481 = x86.dm.vbroadcastsd [%451 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %482 = x86.rss.vfmadd231pd %448, %481, %455 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %483 = x86.rss.vfmadd231pd %449, %481, %456 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %484 = x86.dm.vbroadcastsd [%451 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %485 = x86.ri.add %451, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %486 = x86.ri.add %452, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %487 = x86.rss.vfmadd231pd %453, %484, %455 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %488 = x86.rss.vfmadd231pd %454, %484, %456 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %489 = x86.dm.vmovapd [%486] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %490 = x86.dm.vmovapd [%486 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %491 = x86.dm.vbroadcastsd [%485] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %492 = x86.rss.vfmadd231pd %458, %491, %489 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %493 = x86.rss.vfmadd231pd %459, %491, %490 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %494 = x86.dm.vbroadcastsd [%485 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %495 = x86.rss.vfmadd231pd %461, %494, %489 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %496 = x86.rss.vfmadd231pd %462, %494, %490 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %497 = x86.dm.vbroadcastsd [%485 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %498 = x86.rss.vfmadd231pd %464, %497, %489 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %499 = x86.rss.vfmadd231pd %465, %497, %490 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %500 = x86.dm.vbroadcastsd [%485 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %501 = x86.rss.vfmadd231pd %467, %500, %489 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %502 = x86.rss.vfmadd231pd %468, %500, %490 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %503 = x86.dm.vbroadcastsd [%485 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %504 = x86.rss.vfmadd231pd %470, %503, %489 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %505 = x86.rss.vfmadd231pd %471, %503, %490 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %506 = x86.dm.vbroadcastsd [%485 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %507 = x86.rss.vfmadd231pd %473, %506, %489 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %508 = x86.rss.vfmadd231pd %474, %506, %490 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %509 = x86.dm.vbroadcastsd [%485 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %510 = x86.rss.vfmadd231pd %476, %509, %489 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %511 = x86.rss.vfmadd231pd %477, %509, %490 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %512 = x86.dm.vbroadcastsd [%485 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %513 = x86.rss.vfmadd231pd %479, %512, %489 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %514 = x86.rss.vfmadd231pd %480, %512, %490 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %515 = x86.dm.vbroadcastsd [%485 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %516 = x86.rss.vfmadd231pd %482, %515, %489 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %517 = x86.rss.vfmadd231pd %483, %515, %490 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %518 = x86.dm.vbroadcastsd [%485 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %519 = x86.ri.add %485, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %520 = x86.ri.add %486, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %521 = x86.rss.vfmadd231pd %487, %518, %489 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %522 = x86.rss.vfmadd231pd %488, %518, %490 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %523 = x86.dm.vmovapd [%520] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %524 = x86.dm.vmovapd [%520 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %525 = x86.dm.vbroadcastsd [%519] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %526 = x86.rss.vfmadd231pd %492, %525, %523 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %527 = x86.rss.vfmadd231pd %493, %525, %524 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %528 = x86.dm.vbroadcastsd [%519 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %529 = x86.rss.vfmadd231pd %495, %528, %523 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %530 = x86.rss.vfmadd231pd %496, %528, %524 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %531 = x86.dm.vbroadcastsd [%519 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %532 = x86.rss.vfmadd231pd %498, %531, %523 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %533 = x86.rss.vfmadd231pd %499, %531, %524 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %534 = x86.dm.vbroadcastsd [%519 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %535 = x86.rss.vfmadd231pd %501, %534, %523 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %536 = x86.rss.vfmadd231pd %502, %534, %524 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %537 = x86.dm.vbroadcastsd [%519 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %538 = x86.rss.vfmadd231pd %504, %537, %523 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %539 = x86.rss.vfmadd231pd %505, %537, %524 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %540 = x86.dm.vbroadcastsd [%519 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %541 = x86.rss.vfmadd231pd %507, %540, %523 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %542 = x86.rss.vfmadd231pd %508, %540, %524 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %543 = x86.dm.vbroadcastsd [%519 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %544 = x86.rss.vfmadd231pd %510, %543, %523 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %545 = x86.rss.vfmadd231pd %511, %543, %524 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %546 = x86.dm.vbroadcastsd [%519 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %547 = x86.rss.vfmadd231pd %513, %546, %523 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %548 = x86.rss.vfmadd231pd %514, %546, %524 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %549 = x86.dm.vbroadcastsd [%519 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %550 = x86.rss.vfmadd231pd %516, %549, %523 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %551 = x86.rss.vfmadd231pd %517, %549, %524 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %552 = x86.dm.vbroadcastsd [%519 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %553 = x86.ri.add %519, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %554 = x86.ri.add %520, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %555 = x86.rss.vfmadd231pd %521, %552, %523 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %556 = x86.rss.vfmadd231pd %522, %552, %524 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %557 = x86.dm.vmovapd [%554] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %558 = x86.dm.vmovapd [%554 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %559 = x86.dm.vbroadcastsd [%553] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %560 = x86.rss.vfmadd231pd %526, %559, %557 : (!x86.avx512reg<zmm12>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm12>
// CHECK-NEXT:      %561 = x86.rss.vfmadd231pd %527, %559, %558 : (!x86.avx512reg<zmm13>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm13>
// CHECK-NEXT:      %562 = x86.dm.vbroadcastsd [%553 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %563 = x86.rss.vfmadd231pd %529, %562, %557 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %564 = x86.rss.vfmadd231pd %530, %562, %558 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %565 = x86.dm.vbroadcastsd [%553 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %566 = x86.rss.vfmadd231pd %532, %565, %557 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %567 = x86.rss.vfmadd231pd %533, %565, %558 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %568 = x86.dm.vbroadcastsd [%553 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %569 = x86.rss.vfmadd231pd %535, %568, %557 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %570 = x86.rss.vfmadd231pd %536, %568, %558 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %571 = x86.dm.vbroadcastsd [%553 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %572 = x86.rss.vfmadd231pd %538, %571, %557 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %573 = x86.rss.vfmadd231pd %539, %571, %558 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %574 = x86.dm.vbroadcastsd [%553 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %575 = x86.rss.vfmadd231pd %541, %574, %557 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %576 = x86.rss.vfmadd231pd %542, %574, %558 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %577 = x86.dm.vbroadcastsd [%553 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %578 = x86.rss.vfmadd231pd %544, %577, %557 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %579 = x86.rss.vfmadd231pd %545, %577, %558 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %580 = x86.dm.vbroadcastsd [%553 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %581 = x86.rss.vfmadd231pd %547, %580, %557 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %582 = x86.rss.vfmadd231pd %548, %580, %558 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %583 = x86.dm.vbroadcastsd [%553 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %584 = x86.rss.vfmadd231pd %550, %583, %557 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %585 = x86.rss.vfmadd231pd %551, %583, %558 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %586 = x86.dm.vbroadcastsd [%553 + 1152] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %587 = x86.ri.add %553, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %588 = x86.ri.add %554, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %589 = x86.rss.vfmadd231pd %555, %586, %557 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %590 = x86.rss.vfmadd231pd %556, %586, %558 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %591 = x86.ri.sub %587, 128 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      x86.ms.vmovapd [%21], %560 : (!x86.reg64<rdx>, !x86.avx512reg<zmm12>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 64], %561 : (!x86.reg64<rdx>, !x86.avx512reg<zmm13>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 128], %563 : (!x86.reg64<rdx>, !x86.avx512reg<zmm14>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 192], %564 : (!x86.reg64<rdx>, !x86.avx512reg<zmm15>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 256], %566 : (!x86.reg64<rdx>, !x86.avx512reg<zmm16>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 320], %567 : (!x86.reg64<rdx>, !x86.avx512reg<zmm17>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 384], %569 : (!x86.reg64<rdx>, !x86.avx512reg<zmm18>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 448], %570 : (!x86.reg64<rdx>, !x86.avx512reg<zmm19>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 512], %572 : (!x86.reg64<rdx>, !x86.avx512reg<zmm20>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 576], %573 : (!x86.reg64<rdx>, !x86.avx512reg<zmm21>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 640], %575 : (!x86.reg64<rdx>, !x86.avx512reg<zmm22>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 704], %576 : (!x86.reg64<rdx>, !x86.avx512reg<zmm23>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 768], %578 : (!x86.reg64<rdx>, !x86.avx512reg<zmm24>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 832], %579 : (!x86.reg64<rdx>, !x86.avx512reg<zmm25>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 896], %581 : (!x86.reg64<rdx>, !x86.avx512reg<zmm26>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 960], %582 : (!x86.reg64<rdx>, !x86.avx512reg<zmm27>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 1024], %584 : (!x86.reg64<rdx>, !x86.avx512reg<zmm28>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 1088], %585 : (!x86.reg64<rdx>, !x86.avx512reg<zmm29>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 1152], %589 : (!x86.reg64<rdx>, !x86.avx512reg<zmm30>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%21 + 1216], %590 : (!x86.reg64<rdx>, !x86.avx512reg<zmm31>) -> ()
// CHECK-NEXT:      %592 = x86.ri.add %21, 128 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:      %593 = x86.ri.sub %588, 1920 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %594 = x86.si.cmp %26, 16 : (!x86.reg64<r10>) -> !x86.rflags<rflags>
// CHECK-NEXT:      x86.c.jl %594 : !x86.rflags<rflags>, ^bb2(%593 : !x86.reg64<rdi>, %591 : !x86.reg64<rsi>, %592 : !x86.reg64<rdx>, %22 : !x86.reg64<rbp>, %23 : !x86.reg64<rsp>, %24 : !x86.reg64<r11>, %26 : !x86.reg64<r10>), ^bb3(%593 : !x86.reg64<rdi>, %591 : !x86.reg64<rsi>, %592 : !x86.reg64<rdx>, %22 : !x86.reg64<rbp>, %23 : !x86.reg64<rsp>, %24 : !x86.reg64<r11>, %26 : !x86.reg64<r10>)
// CHECK-NEXT:    ^bb3(%595: !x86.reg64<rdi>, %596: !x86.reg64<rsi>, %597: !x86.reg64<rdx>, %598: !x86.reg64<rbp>, %599: !x86.reg64<rsp>, %600: !x86.reg64<r11>, %601: !x86.reg64<r10>):
// CHECK-NEXT:      %602 = x86.ri.add %597, 1152 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:      %603 = x86.ri.add %596, 1280 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %604 = x86.ri.sub %595, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %605 = x86.si.cmp %600, 20 : (!x86.reg64<r11>) -> !x86.rflags<rflags>
// CHECK-NEXT:      x86.c.jl %605 : !x86.rflags<rflags>, ^bb1(%604 : !x86.reg64<rdi>, %603 : !x86.reg64<rsi>, %602 : !x86.reg64<rdx>, %598 : !x86.reg64<rbp>, %599 : !x86.reg64<rsp>, %600 : !x86.reg64<r11>), ^bb4(%604 : !x86.reg64<rdi>, %603 : !x86.reg64<rsi>, %602 : !x86.reg64<rdx>, %598 : !x86.reg64<rbp>, %599 : !x86.reg64<rsp>, %600 : !x86.reg64<r11>)
// CHECK-NEXT:    ^bb4(%606: !x86.reg64<rdi>, %607: !x86.reg64<rsi>, %608: !x86.reg64<rdx>, %609: !x86.reg64<rbp>, %610: !x86.reg64<rsp>, %611: !x86.reg64<r11>):
// CHECK-NEXT:      %612 = x86.di.mov 20 : () -> !x86.reg64<r11>
// CHECK-NEXT:      x86.fallthrough ^bb5(%606 : !x86.reg64<rdi>, %607 : !x86.reg64<rsi>, %608 : !x86.reg64<rdx>, %609 : !x86.reg64<rbp>, %610 : !x86.reg64<rsp>, %612 : !x86.reg64<r11>)
// CHECK-NEXT:    ^bb5(%613: !x86.reg64<rdi>, %614: !x86.reg64<rsi>, %615: !x86.reg64<rdx>, %616: !x86.reg64<rbp>, %617: !x86.reg64<rsp>, %618: !x86.reg64<r11>):
// CHECK-NEXT:      x86.label "l35"
// CHECK-NEXT:      %619 = x86.ri.add %618, 9 : (!x86.reg64<r11>) -> !x86.reg64<r11>
// CHECK-NEXT:      %620 = x86.di.mov 0 : () -> !x86.reg64<r10>
// CHECK-NEXT:      x86.fallthrough ^bb6(%613 : !x86.reg64<rdi>, %614 : !x86.reg64<rsi>, %615 : !x86.reg64<rdx>, %616 : !x86.reg64<rbp>, %617 : !x86.reg64<rsp>, %619 : !x86.reg64<r11>, %620 : !x86.reg64<r10>)
// CHECK-NEXT:    ^bb6(%621: !x86.reg64<rdi>, %622: !x86.reg64<rsi>, %623: !x86.reg64<rdx>, %624: !x86.reg64<rbp>, %625: !x86.reg64<rsp>, %626: !x86.reg64<r11>, %627: !x86.reg64<r10>):
// CHECK-NEXT:      x86.label "l36"
// CHECK-NEXT:      %628 = x86.ri.add %627, 16 : (!x86.reg64<r10>) -> !x86.reg64<r10>
// CHECK-NEXT:      %629 = x86.dm.vmovapd [%623] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %630 = x86.dm.vmovapd [%623 + 64] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %631 = x86.dm.vmovapd [%623 + 128] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %632 = x86.dm.vmovapd [%623 + 192] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %633 = x86.dm.vmovapd [%623 + 256] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %634 = x86.dm.vmovapd [%623 + 320] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %635 = x86.dm.vmovapd [%623 + 384] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %636 = x86.dm.vmovapd [%623 + 448] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %637 = x86.dm.vmovapd [%623 + 512] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %638 = x86.dm.vmovapd [%623 + 576] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %639 = x86.dm.vmovapd [%623 + 640] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %640 = x86.dm.vmovapd [%623 + 704] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %641 = x86.dm.vmovapd [%623 + 768] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %642 = x86.dm.vmovapd [%623 + 832] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %643 = x86.dm.vmovapd [%623 + 896] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %644 = x86.dm.vmovapd [%623 + 960] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %645 = x86.dm.vmovapd [%623 + 1024] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %646 = x86.dm.vmovapd [%623 + 1088] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %647 = x86.dm.vmovapd [%621] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %648 = x86.dm.vmovapd [%621 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %649 = x86.dm.vbroadcastsd [%622] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %650 = x86.rss.vfmadd231pd %629, %649, %647 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %651 = x86.rss.vfmadd231pd %630, %649, %648 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %652 = x86.dm.vbroadcastsd [%622 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %653 = x86.rss.vfmadd231pd %631, %652, %647 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %654 = x86.rss.vfmadd231pd %632, %652, %648 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %655 = x86.dm.vbroadcastsd [%622 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %656 = x86.rss.vfmadd231pd %633, %655, %647 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %657 = x86.rss.vfmadd231pd %634, %655, %648 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %658 = x86.dm.vbroadcastsd [%622 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %659 = x86.rss.vfmadd231pd %635, %658, %647 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %660 = x86.rss.vfmadd231pd %636, %658, %648 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %661 = x86.dm.vbroadcastsd [%622 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %662 = x86.rss.vfmadd231pd %637, %661, %647 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %663 = x86.rss.vfmadd231pd %638, %661, %648 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %664 = x86.dm.vbroadcastsd [%622 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %665 = x86.rss.vfmadd231pd %639, %664, %647 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %666 = x86.rss.vfmadd231pd %640, %664, %648 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %667 = x86.dm.vbroadcastsd [%622 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %668 = x86.rss.vfmadd231pd %641, %667, %647 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %669 = x86.rss.vfmadd231pd %642, %667, %648 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %670 = x86.dm.vbroadcastsd [%622 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %671 = x86.rss.vfmadd231pd %643, %670, %647 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %672 = x86.rss.vfmadd231pd %644, %670, %648 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %673 = x86.dm.vbroadcastsd [%622 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %674 = x86.ri.add %622, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %675 = x86.ri.add %621, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %676 = x86.rss.vfmadd231pd %645, %673, %647 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %677 = x86.rss.vfmadd231pd %646, %673, %648 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %678 = x86.dm.vmovapd [%675] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %679 = x86.dm.vmovapd [%675 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %680 = x86.dm.vbroadcastsd [%674] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %681 = x86.rss.vfmadd231pd %650, %680, %678 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %682 = x86.rss.vfmadd231pd %651, %680, %679 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %683 = x86.dm.vbroadcastsd [%674 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %684 = x86.rss.vfmadd231pd %653, %683, %678 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %685 = x86.rss.vfmadd231pd %654, %683, %679 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %686 = x86.dm.vbroadcastsd [%674 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %687 = x86.rss.vfmadd231pd %656, %686, %678 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %688 = x86.rss.vfmadd231pd %657, %686, %679 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %689 = x86.dm.vbroadcastsd [%674 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %690 = x86.rss.vfmadd231pd %659, %689, %678 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %691 = x86.rss.vfmadd231pd %660, %689, %679 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %692 = x86.dm.vbroadcastsd [%674 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %693 = x86.rss.vfmadd231pd %662, %692, %678 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %694 = x86.rss.vfmadd231pd %663, %692, %679 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %695 = x86.dm.vbroadcastsd [%674 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %696 = x86.rss.vfmadd231pd %665, %695, %678 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %697 = x86.rss.vfmadd231pd %666, %695, %679 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %698 = x86.dm.vbroadcastsd [%674 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %699 = x86.rss.vfmadd231pd %668, %698, %678 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %700 = x86.rss.vfmadd231pd %669, %698, %679 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %701 = x86.dm.vbroadcastsd [%674 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %702 = x86.rss.vfmadd231pd %671, %701, %678 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %703 = x86.rss.vfmadd231pd %672, %701, %679 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %704 = x86.dm.vbroadcastsd [%674 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %705 = x86.ri.add %674, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %706 = x86.ri.add %675, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %707 = x86.rss.vfmadd231pd %676, %704, %678 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %708 = x86.rss.vfmadd231pd %677, %704, %679 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %709 = x86.dm.vmovapd [%706] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %710 = x86.dm.vmovapd [%706 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %711 = x86.dm.vbroadcastsd [%705] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %712 = x86.rss.vfmadd231pd %681, %711, %709 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %713 = x86.rss.vfmadd231pd %682, %711, %710 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %714 = x86.dm.vbroadcastsd [%705 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %715 = x86.rss.vfmadd231pd %684, %714, %709 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %716 = x86.rss.vfmadd231pd %685, %714, %710 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %717 = x86.dm.vbroadcastsd [%705 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %718 = x86.rss.vfmadd231pd %687, %717, %709 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %719 = x86.rss.vfmadd231pd %688, %717, %710 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %720 = x86.dm.vbroadcastsd [%705 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %721 = x86.rss.vfmadd231pd %690, %720, %709 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %722 = x86.rss.vfmadd231pd %691, %720, %710 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %723 = x86.dm.vbroadcastsd [%705 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %724 = x86.rss.vfmadd231pd %693, %723, %709 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %725 = x86.rss.vfmadd231pd %694, %723, %710 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %726 = x86.dm.vbroadcastsd [%705 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %727 = x86.rss.vfmadd231pd %696, %726, %709 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %728 = x86.rss.vfmadd231pd %697, %726, %710 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %729 = x86.dm.vbroadcastsd [%705 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %730 = x86.rss.vfmadd231pd %699, %729, %709 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %731 = x86.rss.vfmadd231pd %700, %729, %710 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %732 = x86.dm.vbroadcastsd [%705 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %733 = x86.rss.vfmadd231pd %702, %732, %709 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %734 = x86.rss.vfmadd231pd %703, %732, %710 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %735 = x86.dm.vbroadcastsd [%705 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %736 = x86.ri.add %705, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %737 = x86.ri.add %706, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %738 = x86.rss.vfmadd231pd %707, %735, %709 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %739 = x86.rss.vfmadd231pd %708, %735, %710 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %740 = x86.dm.vmovapd [%737] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %741 = x86.dm.vmovapd [%737 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %742 = x86.dm.vbroadcastsd [%736] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %743 = x86.rss.vfmadd231pd %712, %742, %740 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %744 = x86.rss.vfmadd231pd %713, %742, %741 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %745 = x86.dm.vbroadcastsd [%736 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %746 = x86.rss.vfmadd231pd %715, %745, %740 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %747 = x86.rss.vfmadd231pd %716, %745, %741 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %748 = x86.dm.vbroadcastsd [%736 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %749 = x86.rss.vfmadd231pd %718, %748, %740 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %750 = x86.rss.vfmadd231pd %719, %748, %741 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %751 = x86.dm.vbroadcastsd [%736 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %752 = x86.rss.vfmadd231pd %721, %751, %740 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %753 = x86.rss.vfmadd231pd %722, %751, %741 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %754 = x86.dm.vbroadcastsd [%736 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %755 = x86.rss.vfmadd231pd %724, %754, %740 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %756 = x86.rss.vfmadd231pd %725, %754, %741 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %757 = x86.dm.vbroadcastsd [%736 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %758 = x86.rss.vfmadd231pd %727, %757, %740 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %759 = x86.rss.vfmadd231pd %728, %757, %741 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %760 = x86.dm.vbroadcastsd [%736 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %761 = x86.rss.vfmadd231pd %730, %760, %740 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %762 = x86.rss.vfmadd231pd %731, %760, %741 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %763 = x86.dm.vbroadcastsd [%736 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %764 = x86.rss.vfmadd231pd %733, %763, %740 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %765 = x86.rss.vfmadd231pd %734, %763, %741 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %766 = x86.dm.vbroadcastsd [%736 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %767 = x86.ri.add %736, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %768 = x86.ri.add %737, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %769 = x86.rss.vfmadd231pd %738, %766, %740 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %770 = x86.rss.vfmadd231pd %739, %766, %741 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %771 = x86.dm.vmovapd [%768] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %772 = x86.dm.vmovapd [%768 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %773 = x86.dm.vbroadcastsd [%767] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %774 = x86.rss.vfmadd231pd %743, %773, %771 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %775 = x86.rss.vfmadd231pd %744, %773, %772 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %776 = x86.dm.vbroadcastsd [%767 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %777 = x86.rss.vfmadd231pd %746, %776, %771 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %778 = x86.rss.vfmadd231pd %747, %776, %772 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %779 = x86.dm.vbroadcastsd [%767 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %780 = x86.rss.vfmadd231pd %749, %779, %771 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %781 = x86.rss.vfmadd231pd %750, %779, %772 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %782 = x86.dm.vbroadcastsd [%767 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %783 = x86.rss.vfmadd231pd %752, %782, %771 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %784 = x86.rss.vfmadd231pd %753, %782, %772 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %785 = x86.dm.vbroadcastsd [%767 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %786 = x86.rss.vfmadd231pd %755, %785, %771 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %787 = x86.rss.vfmadd231pd %756, %785, %772 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %788 = x86.dm.vbroadcastsd [%767 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %789 = x86.rss.vfmadd231pd %758, %788, %771 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %790 = x86.rss.vfmadd231pd %759, %788, %772 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %791 = x86.dm.vbroadcastsd [%767 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %792 = x86.rss.vfmadd231pd %761, %791, %771 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %793 = x86.rss.vfmadd231pd %762, %791, %772 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %794 = x86.dm.vbroadcastsd [%767 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %795 = x86.rss.vfmadd231pd %764, %794, %771 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %796 = x86.rss.vfmadd231pd %765, %794, %772 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %797 = x86.dm.vbroadcastsd [%767 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %798 = x86.ri.add %767, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %799 = x86.ri.add %768, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %800 = x86.rss.vfmadd231pd %769, %797, %771 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %801 = x86.rss.vfmadd231pd %770, %797, %772 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %802 = x86.dm.vmovapd [%799] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %803 = x86.dm.vmovapd [%799 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %804 = x86.dm.vbroadcastsd [%798] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %805 = x86.rss.vfmadd231pd %774, %804, %802 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %806 = x86.rss.vfmadd231pd %775, %804, %803 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %807 = x86.dm.vbroadcastsd [%798 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %808 = x86.rss.vfmadd231pd %777, %807, %802 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %809 = x86.rss.vfmadd231pd %778, %807, %803 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %810 = x86.dm.vbroadcastsd [%798 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %811 = x86.rss.vfmadd231pd %780, %810, %802 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %812 = x86.rss.vfmadd231pd %781, %810, %803 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %813 = x86.dm.vbroadcastsd [%798 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %814 = x86.rss.vfmadd231pd %783, %813, %802 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %815 = x86.rss.vfmadd231pd %784, %813, %803 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %816 = x86.dm.vbroadcastsd [%798 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %817 = x86.rss.vfmadd231pd %786, %816, %802 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %818 = x86.rss.vfmadd231pd %787, %816, %803 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %819 = x86.dm.vbroadcastsd [%798 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %820 = x86.rss.vfmadd231pd %789, %819, %802 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %821 = x86.rss.vfmadd231pd %790, %819, %803 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %822 = x86.dm.vbroadcastsd [%798 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %823 = x86.rss.vfmadd231pd %792, %822, %802 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %824 = x86.rss.vfmadd231pd %793, %822, %803 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %825 = x86.dm.vbroadcastsd [%798 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %826 = x86.rss.vfmadd231pd %795, %825, %802 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %827 = x86.rss.vfmadd231pd %796, %825, %803 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %828 = x86.dm.vbroadcastsd [%798 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %829 = x86.ri.add %798, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %830 = x86.ri.add %799, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %831 = x86.rss.vfmadd231pd %800, %828, %802 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %832 = x86.rss.vfmadd231pd %801, %828, %803 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %833 = x86.dm.vmovapd [%830] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %834 = x86.dm.vmovapd [%830 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %835 = x86.dm.vbroadcastsd [%829] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %836 = x86.rss.vfmadd231pd %805, %835, %833 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %837 = x86.rss.vfmadd231pd %806, %835, %834 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %838 = x86.dm.vbroadcastsd [%829 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %839 = x86.rss.vfmadd231pd %808, %838, %833 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %840 = x86.rss.vfmadd231pd %809, %838, %834 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %841 = x86.dm.vbroadcastsd [%829 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %842 = x86.rss.vfmadd231pd %811, %841, %833 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %843 = x86.rss.vfmadd231pd %812, %841, %834 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %844 = x86.dm.vbroadcastsd [%829 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %845 = x86.rss.vfmadd231pd %814, %844, %833 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %846 = x86.rss.vfmadd231pd %815, %844, %834 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %847 = x86.dm.vbroadcastsd [%829 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %848 = x86.rss.vfmadd231pd %817, %847, %833 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %849 = x86.rss.vfmadd231pd %818, %847, %834 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %850 = x86.dm.vbroadcastsd [%829 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %851 = x86.rss.vfmadd231pd %820, %850, %833 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %852 = x86.rss.vfmadd231pd %821, %850, %834 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %853 = x86.dm.vbroadcastsd [%829 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %854 = x86.rss.vfmadd231pd %823, %853, %833 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %855 = x86.rss.vfmadd231pd %824, %853, %834 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %856 = x86.dm.vbroadcastsd [%829 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %857 = x86.rss.vfmadd231pd %826, %856, %833 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %858 = x86.rss.vfmadd231pd %827, %856, %834 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %859 = x86.dm.vbroadcastsd [%829 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %860 = x86.ri.add %829, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %861 = x86.ri.add %830, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %862 = x86.rss.vfmadd231pd %831, %859, %833 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %863 = x86.rss.vfmadd231pd %832, %859, %834 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %864 = x86.dm.vmovapd [%861] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %865 = x86.dm.vmovapd [%861 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %866 = x86.dm.vbroadcastsd [%860] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %867 = x86.rss.vfmadd231pd %836, %866, %864 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %868 = x86.rss.vfmadd231pd %837, %866, %865 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %869 = x86.dm.vbroadcastsd [%860 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %870 = x86.rss.vfmadd231pd %839, %869, %864 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %871 = x86.rss.vfmadd231pd %840, %869, %865 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %872 = x86.dm.vbroadcastsd [%860 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %873 = x86.rss.vfmadd231pd %842, %872, %864 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %874 = x86.rss.vfmadd231pd %843, %872, %865 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %875 = x86.dm.vbroadcastsd [%860 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %876 = x86.rss.vfmadd231pd %845, %875, %864 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %877 = x86.rss.vfmadd231pd %846, %875, %865 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %878 = x86.dm.vbroadcastsd [%860 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %879 = x86.rss.vfmadd231pd %848, %878, %864 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %880 = x86.rss.vfmadd231pd %849, %878, %865 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %881 = x86.dm.vbroadcastsd [%860 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %882 = x86.rss.vfmadd231pd %851, %881, %864 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %883 = x86.rss.vfmadd231pd %852, %881, %865 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %884 = x86.dm.vbroadcastsd [%860 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %885 = x86.rss.vfmadd231pd %854, %884, %864 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %886 = x86.rss.vfmadd231pd %855, %884, %865 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %887 = x86.dm.vbroadcastsd [%860 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %888 = x86.rss.vfmadd231pd %857, %887, %864 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %889 = x86.rss.vfmadd231pd %858, %887, %865 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %890 = x86.dm.vbroadcastsd [%860 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %891 = x86.ri.add %860, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %892 = x86.ri.add %861, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %893 = x86.rss.vfmadd231pd %862, %890, %864 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %894 = x86.rss.vfmadd231pd %863, %890, %865 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %895 = x86.dm.vmovapd [%892] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %896 = x86.dm.vmovapd [%892 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %897 = x86.dm.vbroadcastsd [%891] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %898 = x86.rss.vfmadd231pd %867, %897, %895 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %899 = x86.rss.vfmadd231pd %868, %897, %896 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %900 = x86.dm.vbroadcastsd [%891 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %901 = x86.rss.vfmadd231pd %870, %900, %895 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %902 = x86.rss.vfmadd231pd %871, %900, %896 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %903 = x86.dm.vbroadcastsd [%891 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %904 = x86.rss.vfmadd231pd %873, %903, %895 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %905 = x86.rss.vfmadd231pd %874, %903, %896 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %906 = x86.dm.vbroadcastsd [%891 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %907 = x86.rss.vfmadd231pd %876, %906, %895 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %908 = x86.rss.vfmadd231pd %877, %906, %896 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %909 = x86.dm.vbroadcastsd [%891 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %910 = x86.rss.vfmadd231pd %879, %909, %895 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %911 = x86.rss.vfmadd231pd %880, %909, %896 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %912 = x86.dm.vbroadcastsd [%891 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %913 = x86.rss.vfmadd231pd %882, %912, %895 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %914 = x86.rss.vfmadd231pd %883, %912, %896 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %915 = x86.dm.vbroadcastsd [%891 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %916 = x86.rss.vfmadd231pd %885, %915, %895 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %917 = x86.rss.vfmadd231pd %886, %915, %896 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %918 = x86.dm.vbroadcastsd [%891 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %919 = x86.rss.vfmadd231pd %888, %918, %895 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %920 = x86.rss.vfmadd231pd %889, %918, %896 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %921 = x86.dm.vbroadcastsd [%891 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %922 = x86.ri.add %891, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %923 = x86.ri.add %892, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %924 = x86.rss.vfmadd231pd %893, %921, %895 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %925 = x86.rss.vfmadd231pd %894, %921, %896 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %926 = x86.dm.vmovapd [%923] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %927 = x86.dm.vmovapd [%923 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %928 = x86.dm.vbroadcastsd [%922] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %929 = x86.rss.vfmadd231pd %898, %928, %926 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %930 = x86.rss.vfmadd231pd %899, %928, %927 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %931 = x86.dm.vbroadcastsd [%922 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %932 = x86.rss.vfmadd231pd %901, %931, %926 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %933 = x86.rss.vfmadd231pd %902, %931, %927 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %934 = x86.dm.vbroadcastsd [%922 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %935 = x86.rss.vfmadd231pd %904, %934, %926 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %936 = x86.rss.vfmadd231pd %905, %934, %927 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %937 = x86.dm.vbroadcastsd [%922 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %938 = x86.rss.vfmadd231pd %907, %937, %926 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %939 = x86.rss.vfmadd231pd %908, %937, %927 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %940 = x86.dm.vbroadcastsd [%922 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %941 = x86.rss.vfmadd231pd %910, %940, %926 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %942 = x86.rss.vfmadd231pd %911, %940, %927 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %943 = x86.dm.vbroadcastsd [%922 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %944 = x86.rss.vfmadd231pd %913, %943, %926 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %945 = x86.rss.vfmadd231pd %914, %943, %927 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %946 = x86.dm.vbroadcastsd [%922 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %947 = x86.rss.vfmadd231pd %916, %946, %926 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %948 = x86.rss.vfmadd231pd %917, %946, %927 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %949 = x86.dm.vbroadcastsd [%922 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %950 = x86.rss.vfmadd231pd %919, %949, %926 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %951 = x86.rss.vfmadd231pd %920, %949, %927 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %952 = x86.dm.vbroadcastsd [%922 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %953 = x86.ri.add %922, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %954 = x86.ri.add %923, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %955 = x86.rss.vfmadd231pd %924, %952, %926 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %956 = x86.rss.vfmadd231pd %925, %952, %927 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %957 = x86.dm.vmovapd [%954] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %958 = x86.dm.vmovapd [%954 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %959 = x86.dm.vbroadcastsd [%953] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %960 = x86.rss.vfmadd231pd %929, %959, %957 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %961 = x86.rss.vfmadd231pd %930, %959, %958 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %962 = x86.dm.vbroadcastsd [%953 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %963 = x86.rss.vfmadd231pd %932, %962, %957 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %964 = x86.rss.vfmadd231pd %933, %962, %958 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %965 = x86.dm.vbroadcastsd [%953 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %966 = x86.rss.vfmadd231pd %935, %965, %957 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %967 = x86.rss.vfmadd231pd %936, %965, %958 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %968 = x86.dm.vbroadcastsd [%953 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %969 = x86.rss.vfmadd231pd %938, %968, %957 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %970 = x86.rss.vfmadd231pd %939, %968, %958 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %971 = x86.dm.vbroadcastsd [%953 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %972 = x86.rss.vfmadd231pd %941, %971, %957 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %973 = x86.rss.vfmadd231pd %942, %971, %958 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %974 = x86.dm.vbroadcastsd [%953 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %975 = x86.rss.vfmadd231pd %944, %974, %957 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %976 = x86.rss.vfmadd231pd %945, %974, %958 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %977 = x86.dm.vbroadcastsd [%953 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %978 = x86.rss.vfmadd231pd %947, %977, %957 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %979 = x86.rss.vfmadd231pd %948, %977, %958 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %980 = x86.dm.vbroadcastsd [%953 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %981 = x86.rss.vfmadd231pd %950, %980, %957 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %982 = x86.rss.vfmadd231pd %951, %980, %958 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %983 = x86.dm.vbroadcastsd [%953 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %984 = x86.ri.add %953, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %985 = x86.ri.add %954, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %986 = x86.rss.vfmadd231pd %955, %983, %957 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %987 = x86.rss.vfmadd231pd %956, %983, %958 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %988 = x86.dm.vmovapd [%985] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %989 = x86.dm.vmovapd [%985 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %990 = x86.dm.vbroadcastsd [%984] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %991 = x86.rss.vfmadd231pd %960, %990, %988 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %992 = x86.rss.vfmadd231pd %961, %990, %989 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %993 = x86.dm.vbroadcastsd [%984 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %994 = x86.rss.vfmadd231pd %963, %993, %988 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %995 = x86.rss.vfmadd231pd %964, %993, %989 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %996 = x86.dm.vbroadcastsd [%984 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %997 = x86.rss.vfmadd231pd %966, %996, %988 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %998 = x86.rss.vfmadd231pd %967, %996, %989 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %999 = x86.dm.vbroadcastsd [%984 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1000 = x86.rss.vfmadd231pd %969, %999, %988 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %1001 = x86.rss.vfmadd231pd %970, %999, %989 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %1002 = x86.dm.vbroadcastsd [%984 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1003 = x86.rss.vfmadd231pd %972, %1002, %988 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %1004 = x86.rss.vfmadd231pd %973, %1002, %989 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %1005 = x86.dm.vbroadcastsd [%984 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1006 = x86.rss.vfmadd231pd %975, %1005, %988 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %1007 = x86.rss.vfmadd231pd %976, %1005, %989 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %1008 = x86.dm.vbroadcastsd [%984 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1009 = x86.rss.vfmadd231pd %978, %1008, %988 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %1010 = x86.rss.vfmadd231pd %979, %1008, %989 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %1011 = x86.dm.vbroadcastsd [%984 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1012 = x86.rss.vfmadd231pd %981, %1011, %988 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %1013 = x86.rss.vfmadd231pd %982, %1011, %989 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %1014 = x86.dm.vbroadcastsd [%984 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1015 = x86.ri.add %984, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %1016 = x86.ri.add %985, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %1017 = x86.rss.vfmadd231pd %986, %1014, %988 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %1018 = x86.rss.vfmadd231pd %987, %1014, %989 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %1019 = x86.dm.vmovapd [%1016] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %1020 = x86.dm.vmovapd [%1016 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %1021 = x86.dm.vbroadcastsd [%1015] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1022 = x86.rss.vfmadd231pd %991, %1021, %1019 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %1023 = x86.rss.vfmadd231pd %992, %1021, %1020 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %1024 = x86.dm.vbroadcastsd [%1015 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1025 = x86.rss.vfmadd231pd %994, %1024, %1019 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %1026 = x86.rss.vfmadd231pd %995, %1024, %1020 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %1027 = x86.dm.vbroadcastsd [%1015 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1028 = x86.rss.vfmadd231pd %997, %1027, %1019 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %1029 = x86.rss.vfmadd231pd %998, %1027, %1020 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %1030 = x86.dm.vbroadcastsd [%1015 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1031 = x86.rss.vfmadd231pd %1000, %1030, %1019 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %1032 = x86.rss.vfmadd231pd %1001, %1030, %1020 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %1033 = x86.dm.vbroadcastsd [%1015 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1034 = x86.rss.vfmadd231pd %1003, %1033, %1019 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %1035 = x86.rss.vfmadd231pd %1004, %1033, %1020 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %1036 = x86.dm.vbroadcastsd [%1015 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1037 = x86.rss.vfmadd231pd %1006, %1036, %1019 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %1038 = x86.rss.vfmadd231pd %1007, %1036, %1020 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %1039 = x86.dm.vbroadcastsd [%1015 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1040 = x86.rss.vfmadd231pd %1009, %1039, %1019 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %1041 = x86.rss.vfmadd231pd %1010, %1039, %1020 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %1042 = x86.dm.vbroadcastsd [%1015 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1043 = x86.rss.vfmadd231pd %1012, %1042, %1019 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %1044 = x86.rss.vfmadd231pd %1013, %1042, %1020 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %1045 = x86.dm.vbroadcastsd [%1015 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1046 = x86.ri.add %1015, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %1047 = x86.ri.add %1016, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %1048 = x86.rss.vfmadd231pd %1017, %1045, %1019 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %1049 = x86.rss.vfmadd231pd %1018, %1045, %1020 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %1050 = x86.dm.vmovapd [%1047] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %1051 = x86.dm.vmovapd [%1047 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %1052 = x86.dm.vbroadcastsd [%1046] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1053 = x86.rss.vfmadd231pd %1022, %1052, %1050 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %1054 = x86.rss.vfmadd231pd %1023, %1052, %1051 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %1055 = x86.dm.vbroadcastsd [%1046 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1056 = x86.rss.vfmadd231pd %1025, %1055, %1050 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %1057 = x86.rss.vfmadd231pd %1026, %1055, %1051 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %1058 = x86.dm.vbroadcastsd [%1046 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1059 = x86.rss.vfmadd231pd %1028, %1058, %1050 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %1060 = x86.rss.vfmadd231pd %1029, %1058, %1051 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %1061 = x86.dm.vbroadcastsd [%1046 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1062 = x86.rss.vfmadd231pd %1031, %1061, %1050 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %1063 = x86.rss.vfmadd231pd %1032, %1061, %1051 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %1064 = x86.dm.vbroadcastsd [%1046 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1065 = x86.rss.vfmadd231pd %1034, %1064, %1050 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %1066 = x86.rss.vfmadd231pd %1035, %1064, %1051 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %1067 = x86.dm.vbroadcastsd [%1046 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1068 = x86.rss.vfmadd231pd %1037, %1067, %1050 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %1069 = x86.rss.vfmadd231pd %1038, %1067, %1051 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %1070 = x86.dm.vbroadcastsd [%1046 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1071 = x86.rss.vfmadd231pd %1040, %1070, %1050 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %1072 = x86.rss.vfmadd231pd %1041, %1070, %1051 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %1073 = x86.dm.vbroadcastsd [%1046 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1074 = x86.rss.vfmadd231pd %1043, %1073, %1050 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %1075 = x86.rss.vfmadd231pd %1044, %1073, %1051 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %1076 = x86.dm.vbroadcastsd [%1046 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1077 = x86.ri.add %1046, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %1078 = x86.ri.add %1047, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %1079 = x86.rss.vfmadd231pd %1048, %1076, %1050 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %1080 = x86.rss.vfmadd231pd %1049, %1076, %1051 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %1081 = x86.dm.vmovapd [%1078] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %1082 = x86.dm.vmovapd [%1078 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %1083 = x86.dm.vbroadcastsd [%1077] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1084 = x86.rss.vfmadd231pd %1053, %1083, %1081 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %1085 = x86.rss.vfmadd231pd %1054, %1083, %1082 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %1086 = x86.dm.vbroadcastsd [%1077 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1087 = x86.rss.vfmadd231pd %1056, %1086, %1081 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %1088 = x86.rss.vfmadd231pd %1057, %1086, %1082 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %1089 = x86.dm.vbroadcastsd [%1077 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1090 = x86.rss.vfmadd231pd %1059, %1089, %1081 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %1091 = x86.rss.vfmadd231pd %1060, %1089, %1082 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %1092 = x86.dm.vbroadcastsd [%1077 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1093 = x86.rss.vfmadd231pd %1062, %1092, %1081 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %1094 = x86.rss.vfmadd231pd %1063, %1092, %1082 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %1095 = x86.dm.vbroadcastsd [%1077 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1096 = x86.rss.vfmadd231pd %1065, %1095, %1081 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %1097 = x86.rss.vfmadd231pd %1066, %1095, %1082 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %1098 = x86.dm.vbroadcastsd [%1077 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1099 = x86.rss.vfmadd231pd %1068, %1098, %1081 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %1100 = x86.rss.vfmadd231pd %1069, %1098, %1082 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %1101 = x86.dm.vbroadcastsd [%1077 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1102 = x86.rss.vfmadd231pd %1071, %1101, %1081 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %1103 = x86.rss.vfmadd231pd %1072, %1101, %1082 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %1104 = x86.dm.vbroadcastsd [%1077 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1105 = x86.rss.vfmadd231pd %1074, %1104, %1081 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %1106 = x86.rss.vfmadd231pd %1075, %1104, %1082 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %1107 = x86.dm.vbroadcastsd [%1077 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1108 = x86.ri.add %1077, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %1109 = x86.ri.add %1078, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %1110 = x86.rss.vfmadd231pd %1079, %1107, %1081 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %1111 = x86.rss.vfmadd231pd %1080, %1107, %1082 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %1112 = x86.dm.vmovapd [%1109] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT:      %1113 = x86.dm.vmovapd [%1109 + 64] : (!x86.reg64<rdi>) -> !x86.avx512reg<zmm2>
// CHECK-NEXT:      %1114 = x86.dm.vbroadcastsd [%1108] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1115 = x86.rss.vfmadd231pd %1084, %1114, %1112 : (!x86.avx512reg<zmm14>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm14>
// CHECK-NEXT:      %1116 = x86.rss.vfmadd231pd %1085, %1114, %1113 : (!x86.avx512reg<zmm15>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm15>
// CHECK-NEXT:      %1117 = x86.dm.vbroadcastsd [%1108 + 128] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1118 = x86.rss.vfmadd231pd %1087, %1117, %1112 : (!x86.avx512reg<zmm16>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm16>
// CHECK-NEXT:      %1119 = x86.rss.vfmadd231pd %1088, %1117, %1113 : (!x86.avx512reg<zmm17>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm17>
// CHECK-NEXT:      %1120 = x86.dm.vbroadcastsd [%1108 + 256] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1121 = x86.rss.vfmadd231pd %1090, %1120, %1112 : (!x86.avx512reg<zmm18>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm18>
// CHECK-NEXT:      %1122 = x86.rss.vfmadd231pd %1091, %1120, %1113 : (!x86.avx512reg<zmm19>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm19>
// CHECK-NEXT:      %1123 = x86.dm.vbroadcastsd [%1108 + 384] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1124 = x86.rss.vfmadd231pd %1093, %1123, %1112 : (!x86.avx512reg<zmm20>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm20>
// CHECK-NEXT:      %1125 = x86.rss.vfmadd231pd %1094, %1123, %1113 : (!x86.avx512reg<zmm21>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm21>
// CHECK-NEXT:      %1126 = x86.dm.vbroadcastsd [%1108 + 512] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1127 = x86.rss.vfmadd231pd %1096, %1126, %1112 : (!x86.avx512reg<zmm22>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm22>
// CHECK-NEXT:      %1128 = x86.rss.vfmadd231pd %1097, %1126, %1113 : (!x86.avx512reg<zmm23>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm23>
// CHECK-NEXT:      %1129 = x86.dm.vbroadcastsd [%1108 + 640] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1130 = x86.rss.vfmadd231pd %1099, %1129, %1112 : (!x86.avx512reg<zmm24>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm24>
// CHECK-NEXT:      %1131 = x86.rss.vfmadd231pd %1100, %1129, %1113 : (!x86.avx512reg<zmm25>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm25>
// CHECK-NEXT:      %1132 = x86.dm.vbroadcastsd [%1108 + 768] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1133 = x86.rss.vfmadd231pd %1102, %1132, %1112 : (!x86.avx512reg<zmm26>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm26>
// CHECK-NEXT:      %1134 = x86.rss.vfmadd231pd %1103, %1132, %1113 : (!x86.avx512reg<zmm27>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm27>
// CHECK-NEXT:      %1135 = x86.dm.vbroadcastsd [%1108 + 896] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1136 = x86.rss.vfmadd231pd %1105, %1135, %1112 : (!x86.avx512reg<zmm28>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm28>
// CHECK-NEXT:      %1137 = x86.rss.vfmadd231pd %1106, %1135, %1113 : (!x86.avx512reg<zmm29>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm29>
// CHECK-NEXT:      %1138 = x86.dm.vbroadcastsd [%1108 + 1024] : (!x86.reg64<rsi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT:      %1139 = x86.ri.add %1108, 8 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %1140 = x86.ri.add %1109, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %1141 = x86.rss.vfmadd231pd %1110, %1138, %1112 : (!x86.avx512reg<zmm30>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm30>
// CHECK-NEXT:      %1142 = x86.rss.vfmadd231pd %1111, %1138, %1113 : (!x86.avx512reg<zmm31>, !x86.avx512reg<zmm0>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm31>
// CHECK-NEXT:      %1143 = x86.ri.sub %1139, 128 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      x86.ms.vmovapd [%623], %1115 : (!x86.reg64<rdx>, !x86.avx512reg<zmm14>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 64], %1116 : (!x86.reg64<rdx>, !x86.avx512reg<zmm15>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 128], %1118 : (!x86.reg64<rdx>, !x86.avx512reg<zmm16>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 192], %1119 : (!x86.reg64<rdx>, !x86.avx512reg<zmm17>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 256], %1121 : (!x86.reg64<rdx>, !x86.avx512reg<zmm18>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 320], %1122 : (!x86.reg64<rdx>, !x86.avx512reg<zmm19>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 384], %1124 : (!x86.reg64<rdx>, !x86.avx512reg<zmm20>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 448], %1125 : (!x86.reg64<rdx>, !x86.avx512reg<zmm21>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 512], %1127 : (!x86.reg64<rdx>, !x86.avx512reg<zmm22>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 576], %1128 : (!x86.reg64<rdx>, !x86.avx512reg<zmm23>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 640], %1130 : (!x86.reg64<rdx>, !x86.avx512reg<zmm24>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 704], %1131 : (!x86.reg64<rdx>, !x86.avx512reg<zmm25>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 768], %1133 : (!x86.reg64<rdx>, !x86.avx512reg<zmm26>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 832], %1134 : (!x86.reg64<rdx>, !x86.avx512reg<zmm27>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 896], %1136 : (!x86.reg64<rdx>, !x86.avx512reg<zmm28>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 960], %1137 : (!x86.reg64<rdx>, !x86.avx512reg<zmm29>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 1024], %1141 : (!x86.reg64<rdx>, !x86.avx512reg<zmm30>) -> ()
// CHECK-NEXT:      x86.ms.vmovapd [%623 + 1088], %1142 : (!x86.reg64<rdx>, !x86.avx512reg<zmm31>) -> ()
// CHECK-NEXT:      %1144 = x86.ri.add %623, 128 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:      %1145 = x86.ri.sub %1140, 1920 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %1146 = x86.si.cmp %628, 16 : (!x86.reg64<r10>) -> !x86.rflags<rflags>
// CHECK-NEXT:      x86.c.jl %1146 : !x86.rflags<rflags>, ^bb6(%1145 : !x86.reg64<rdi>, %1143 : !x86.reg64<rsi>, %1144 : !x86.reg64<rdx>, %624 : !x86.reg64<rbp>, %625 : !x86.reg64<rsp>, %626 : !x86.reg64<r11>, %628 : !x86.reg64<r10>), ^bb7(%1145 : !x86.reg64<rdi>, %1143 : !x86.reg64<rsi>, %1144 : !x86.reg64<rdx>, %624 : !x86.reg64<rbp>, %625 : !x86.reg64<rsp>, %626 : !x86.reg64<r11>, %628 : !x86.reg64<r10>)
// CHECK-NEXT:    ^bb7(%1147: !x86.reg64<rdi>, %1148: !x86.reg64<rsi>, %1149: !x86.reg64<rdx>, %1150: !x86.reg64<rbp>, %1151: !x86.reg64<rsp>, %1152: !x86.reg64<r11>, %1153: !x86.reg64<r10>):
// CHECK-NEXT:      %1154 = x86.ri.add %1149, 1024 : (!x86.reg64<rdx>) -> !x86.reg64<rdx>
// CHECK-NEXT:      %1155 = x86.ri.add %1148, 1152 : (!x86.reg64<rsi>) -> !x86.reg64<rsi>
// CHECK-NEXT:      %1156 = x86.ri.sub %1147, 128 : (!x86.reg64<rdi>) -> !x86.reg64<rdi>
// CHECK-NEXT:      %1157 = x86.si.cmp %1152, 29 : (!x86.reg64<r11>) -> !x86.rflags<rflags>
// CHECK-NEXT:      x86.c.jl %1157 : !x86.rflags<rflags>, ^bb5(%1156 : !x86.reg64<rdi>, %1155 : !x86.reg64<rsi>, %1154 : !x86.reg64<rdx>, %1150 : !x86.reg64<rbp>, %1151 : !x86.reg64<rsp>, %1152 : !x86.reg64<r11>), ^bb8(%1156 : !x86.reg64<rdi>, %1155 : !x86.reg64<rsi>, %1154 : !x86.reg64<rdx>, %1150 : !x86.reg64<rbp>, %1151 : !x86.reg64<rsp>, %1152 : !x86.reg64<r11>)
// CHECK-NEXT:    ^bb8(%1158: !x86.reg64<rdi>, %1159: !x86.reg64<rsi>, %1160: !x86.reg64<rdx>, %1161: !x86.reg64<rbp>, %1162: !x86.reg64<rsp>, %1163: !x86.reg64<r11>):
// CHECK-NEXT:      %1164 = x86.ds.mov %1161 : (!x86.reg64<rbp>) -> !x86.reg64<rsp>
// CHECK-NEXT:      %1165, %1166 = x86.d.pop %1164 : (!x86.reg64<rsp>) -> (!x86.reg64<rsp>, !x86.reg64<rbp>)
// CHECK-NEXT:      x86_func.ret
// CHECK-NEXT:    }
// CHECK-NEXT:  }
