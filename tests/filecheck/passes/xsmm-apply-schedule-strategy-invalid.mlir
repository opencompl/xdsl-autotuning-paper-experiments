// RUN: xdsl-opt %s --verify-diagnostics -p 'xsmm-apply-schedule{strategy=unknown}' | filecheck %s

builtin.module {}

// CHECK: unknown XSMM strategy 'unknown'; expected one of: libxsmm-skx, libxsmm-skx-fsdbcst, libxsmm-skx-fsdbcst-zen4, libxsmm-skx-nofsdbcst, libxsmm-skx-nofsdbcst-narrowtail, libxsmm-skx-plusnarrow, llvm-skx-narrow-fsdbcst{{$}}
