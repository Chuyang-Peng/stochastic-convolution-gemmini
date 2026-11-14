// ECE 6380 Group 8 -- Gemmini fixed-point convolution baseline.
//
// Runs the im2col'd Gabor convolution  C[M][N] = A[M][K] * B[K][N]
// (int8 inputs, int32 accumulation, full-width int32 output) on Gemmini,
// checks every output against the NumPy reference in conv_baseline_data.h,
// and reports cycle counts for:
//   1. a plain C loop on the Rocket CPU (software reference point)
//   2. Gemmini, first ("cold") call   -- includes TLB / cache warm-up
//   3. Gemmini, second ("warm") call  -- steady-state number to report
//
// Based on gemmini-rocc-tests/bareMetalC/tiled_matmul_ws_full_C.c.
// The run script copies this file and data/testset/conv_baseline_data.h
// into gemmini-rocc-tests/bareMetalC/ and builds it there.

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"
#include "conv_baseline_data.h"

static acc_t C_cpu[CONV_M][CONV_N] row_align_acc(1);
static acc_t C_gem[CONV_M][CONV_N] row_align_acc(1);

static void cpu_matmul(void) {
  for (size_t i = 0; i < CONV_M; i++)
    for (size_t j = 0; j < CONV_N; j++) {
      acc_t sum = 0;
      for (size_t k = 0; k < CONV_K; k++)
        sum += (acc_t)conv_A[i][k] * (acc_t)conv_B[k][j];
      C_cpu[i][j] = sum;
    }
}

static void gemmini_matmul(void) {
  tiled_matmul_auto(CONV_M, CONV_N, CONV_K,
          (elem_t*)conv_A, (elem_t*)conv_B,
          NULL, (void*)C_gem,                 // no bias, int32 output buffer
          CONV_K, CONV_N, CONV_N, CONV_N,     // row strides of A, B, D, C
          MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
          NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
          false, false,                       // no transposes
          true,                               // full_C: keep int32, no int8 clipping
          false,                              // low_D (unused, no bias)
          0,
          WS);
}

// Returns the number of mismatches and prints the first few.
static int compare(const char *name, acc_t got[CONV_M][CONV_N]) {
  int bad = 0;
  for (size_t i = 0; i < CONV_M; i++)
    for (size_t j = 0; j < CONV_N; j++)
      if (got[i][j] != conv_C_ref[i][j]) {
        if (bad < 5)
          printf("  %s mismatch at [%d][%d]: got %d, expected %d\n",
                 name, (int)i, (int)j, (int)got[i][j], (int)conv_C_ref[i][j]);
        bad++;
      }
  printf("%s: %d/%d outputs match the NumPy reference\n",
         name, CONV_M * CONV_N - bad, CONV_M * CONV_N);
  return bad;
}

int main(void) {
#ifndef BAREMETAL
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    perror("mlockall failed");
    exit(1);
  }
#endif
  printf("conv_baseline: M=%d patches, K=%d, N=%d filters (DIM=%d)\n",
         CONV_M, CONV_K, CONV_N, DIM);

  gemmini_flush(0);

  // 1. CPU reference loop
  uint64_t t0 = read_cycles();
  cpu_matmul();
  uint64_t t1 = read_cycles();

  // 2. Gemmini, cold
  uint64_t t2 = read_cycles();
  gemmini_matmul();
  gemmini_fence();
  uint64_t t3 = read_cycles();

  // 3. Gemmini, warm (clear the output buffer first)
  for (size_t i = 0; i < CONV_M; i++)
    for (size_t j = 0; j < CONV_N; j++)
      C_gem[i][j] = 0;
  uint64_t t4 = read_cycles();
  gemmini_matmul();
  gemmini_fence();
  uint64_t t5 = read_cycles();

  int bad = 0;
  bad += compare("CPU    ", C_cpu);
  bad += compare("Gemmini", C_gem);

  printf("CYCLES cpu=%llu gemmini_cold=%llu gemmini_warm=%llu\n",
         (unsigned long long)(t1 - t0),
         (unsigned long long)(t3 - t2),
         (unsigned long long)(t5 - t4));

  if (bad) {
    printf("FAIL\n");
    exit(1);
  }
  printf("PASS\n");
  exit(0);
}