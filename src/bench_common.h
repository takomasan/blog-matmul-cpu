#ifndef BENCH_COMMON_H
#define BENCH_COMMON_H
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile double sink;
static uint32_t rng = 0x12345678;
static uint32_t random32(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
}
static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) { perror("clock"); exit(1); }
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static void *allocate(size_t count, size_t width) {
    void *p = NULL;
    if (count > SIZE_MAX / width ||
        posix_memalign(&p, 64, count ? count*width : 64)) {
        fprintf(stderr, "allocation failed\n"); exit(1);
    }
    return p;
}

/* Independent double-precision reference and sum of absolute products.
 * This is outside timing. Input floats are exact in double. */
static void reference(size_t M, size_t N, size_t K, const float *A,
                      const float *B, double *R, double *S) {
    memset(R, 0, M*N*sizeof(*R)); memset(S, 0, M*N*sizeof(*S));
    for (size_t m = 0; m < M; ++m)
        for (size_t k = 0; k < K; ++k)
            for (size_t n = 0; n < N; ++n) {
                double p = (double)A[m*K+k] * B[k*N+n];
                R[m*N+n] += p; S[m*N+n] += fabs(p);
            }
}

static double verify(size_t count, size_t K, const float *C,
                     const double *R, const double *S, const char *name) {
    double max_error = 0;
    double u = FLT_EPSILON / 2.0;
    double gamma = K*u / (1.0-K*u);
    for (size_t i = 0; i < count; ++i) {
        double err = fabs((double)C[i]-R[i]);
        /* Standard forward bound for sequential FMA accumulation, plus
         * double reference rounding and a tiny absolute floor for zeros. */
        double bound = (gamma + 4*K*DBL_EPSILON)*S[i] + 1e-12;
        if (!isfinite(C[i]) || err > bound) {
            fprintf(stderr, "%s mismatch at %zu: %.9g vs %.17g (bound %.3g)\n",
                    name, i, C[i], R[i], bound); exit(1);
        }
        if (err > max_error) max_error = err;
    }
    if (count) sink += C[count/2];
    return max_error;
}

static void fill(float *A, size_t count) {
    for (size_t i = 0; i < count; ++i)
        A[i] = (float)((int)(random32() % 20001)-10000) / 10000.0f;
}

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

#endif
