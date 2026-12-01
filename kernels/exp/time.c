#include <inttypes.h>
#include <libxsmm.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "exp.h"
#include "../../headers/perf.h"

#define ITERATIONS (268435456 / LENGTH)

extern void exp_kernel(const libxsmm_meltw_unary_param *param);
extern const unsigned char exp_kernel_end[];
extern void compxsmm_manual_exp_kernel(const libxsmm_meltw_unary_param *param);
extern const unsigned char compxsmm_manual_exp_kernel_end[];
extern void compxsmm_exp_kernel(const libxsmm_meltw_unary_param *param);
extern const unsigned char compxsmm_exp_kernel_end[];
#if EXP_DEGREE == 5
extern void compxsmm_estrin_exp_kernel(const libxsmm_meltw_unary_param *param);
extern const unsigned char compxsmm_estrin_exp_kernel_end[];
#endif

// One call site and page-aligned code buffer shared by all variants.
__attribute__((noinline)) static TIMETY measure(
    libxsmm_meltwfunction_unary kernel, const libxsmm_meltw_unary_param *param) {
  for (int i = 0; i < 1000; ++i) kernel(param);
  time_start();
  for (int i = 0; i < ITERATIONS; ++i) kernel(param);
  return time_end(FREQ) / ITERATIONS;
}

int main(int argc, char **argv) {
  const int reverse = argc == 2 && strcmp(argv[1], "--reverse") == 0;
  if (argc != 1 && !reverse) {
    fputs("usage: paired.f32.time.o [--reverse]\n", stderr);
    return 2;
  }
  libxsmm_meltwfunction_unary native = exp_init();
  if (!native) return 1;
  libxsmm_kernel_info info = {0};
  if (libxsmm_get_kernel_info((const void *)native, &info) != 0) return 1;
  const struct {
    const char *name;
    libxsmm_meltwfunction_unary kernel;
    size_t size;
  } variants[] = {
      {"libxsmm", native, info.code_size},
      {"xdsl_libxsmm", exp_kernel,
       (uintptr_t)exp_kernel_end - (uintptr_t)exp_kernel},
      {"compxsmm_manual", compxsmm_manual_exp_kernel,
       (uintptr_t)compxsmm_manual_exp_kernel_end - (uintptr_t)compxsmm_manual_exp_kernel},
      {"compxsmm", compxsmm_exp_kernel,
       (uintptr_t)compxsmm_exp_kernel_end - (uintptr_t)compxsmm_exp_kernel},
#if EXP_DEGREE == 5
      {"compxsmm_estrin", compxsmm_estrin_exp_kernel,
       (uintptr_t)compxsmm_estrin_exp_kernel_end - (uintptr_t)compxsmm_estrin_exp_kernel},
#endif
  };
  enum { VARIANTS = sizeof(variants) / sizeof(*variants) };
  const size_t page = (size_t)sysconf(_SC_PAGESIZE);
  size_t capacity = 0;
  for (int v = 0; v < VARIANTS; ++v)
    if (variants[v].size > capacity) capacity = variants[v].size;
  capacity = (capacity + page - 1) / page * page;
  unsigned char *buffer = mmap(NULL, capacity, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (buffer == MAP_FAILED) {
    perror("allocating exp code buffer");
    return 1;
  }

  _Alignas(64) float input[LENGTH + 32], output[LENGTH + 32];
  float saved[LENGTH + 32], expected[VARIANTS][LENGTH];
  for (int i = 0; i < LENGTH + 32; ++i) input[i] = -12345.0f;
  fill_exp_input(input + 16, 42);
  memcpy(saved, input, sizeof(input));
  libxsmm_meltw_unary_param param = {0};
  param.in.primary = input + 16;
  for (int variant = 0; variant < VARIANTS; ++variant) {
    param.out.primary = expected[variant];
    variants[variant].kernel(&param);
  }
  param.out.primary = output + 16;
  time_init();

  // One batch per variant per sweep, always at the page-aligned base. The
  // evaluator reverses variant order on the second of its three sweeps.
  printf("[");
  const char *separator = "";
  for (int position = 0; position < VARIANTS; ++position) {
    int variant = reverse ? VARIANTS - 1 - position : position;
    // The kernels contain only local branches and inline RIP-relative
    // constants, so copying preserves their references. Never map RWX.
    if (mprotect(buffer, capacity, PROT_READ | PROT_WRITE)) goto protection_error;
    memset(buffer, 0xcc, capacity);
    memcpy(buffer, (const void *)variants[variant].kernel, variants[variant].size);
    __builtin___clear_cache((char *)buffer, (char *)buffer + variants[variant].size);
    if (mprotect(buffer, capacity, PROT_READ | PROT_EXEC)) goto protection_error;
    for (int i = 0; i < LENGTH + 32; ++i) output[i] = -12345.0f;
    TIMETY elapsed = measure((libxsmm_meltwfunction_unary)buffer, &param);

    // Check the relocated code against its original, outside timing.
    if (memcmp(output + 16, expected[variant], sizeof(expected[variant])) ||
        memcmp(input, saved, sizeof(input))) {
      fputs("Relocated exp changed its output or input.\n", stderr);
      munmap(buffer, capacity);
      return 1;
    }
    for (int i = 0; i < 16; ++i) {
      if (output[i] != -12345.0f || output[LENGTH + 16 + i] != -12345.0f) {
        fputs("Relocated exp overwrote an output guard.\n", stderr);
        munmap(buffer, capacity);
        return 1;
      }
    }
    printf("%s{\"variant\":\"%s\",\"measurement\":\"paired-fixed-v2\","
           "\"placement_offset\":0,\"order\":%d,"
           "\"code_address\":\"0x%" PRIxPTR "\",\"time\":%Lf}",
           separator, variants[variant].name, reverse, (uintptr_t)buffer, elapsed);
    separator = ",";
  }
  puts("]");
  return munmap(buffer, capacity) != 0;

protection_error:
  perror("protecting exp code buffer");
  munmap(buffer, capacity);
  return 1;
}
