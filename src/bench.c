#define _POSIX_C_SOURCE 200809L
#include "matmul.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { VERSIONS = 5, SAMPLES = 7 };
static int first_version;
#include "bench_common.h"

static void test_shape(size_t M, size_t N, size_t K) {
    float *A = allocate(M*K, sizeof(float)), *B = allocate(K*N, sizeof(float));
    float *C = allocate(M*N, sizeof(float));
    double *R = allocate(M*N, sizeof(double)), *S = allocate(M*N, sizeof(double));
    fill(A, M*K); fill(B, K*N);
    reference(M, N, K, A, B, R, S);
    for (int v = 0; v < VERSIONS; ++v) {
        /* NaNs detect missing writes and accidental dependence on old C. */
        for (size_t i = 0; i < M*N; ++i) C[i] = NAN;
        implementations[v].fn(M, N, K, A, B, C);
        verify(M*N, K, C, R, S, implementations[v].name);
    }
    free(A); free(B); free(C); free(R); free(S);
}

static void self_test(void) {
    const size_t shapes[][3] = {
        {0,0,0}, {0,7,5}, {5,0,7}, {3,129,0}, {1,1,1}, {1,9,7},
        {7,1,11}, {3,7,5}, {4,8,1}, {5,9,13}, {8,16,17},
        {63,127,127}, {64,128,128}, {65,129,129}, {67,137,259},
        {129,65,257}
    };
    for (size_t i = 0; i < sizeof(shapes)/sizeof(shapes[0]); ++i)
        test_shape(shapes[i][0], shapes[i][1], shapes[i][2]);
    /* Several deterministic inputs exercise signs, cancellation, and zeros. */
    for (int i = 0; i < 30; ++i) test_shape(random32()%20, random32()%25, random32()%33);
    fprintf(stderr, "PASS: 46 shapes x 5 implementations (double reference)\n");
}

static void benchmark(size_t n, FILE *raw) {
    float *A = allocate(n*n, sizeof(float)), *B = allocate(n*n, sizeof(float));
    float *C = allocate(n*n, sizeof(float));
    double *R = allocate(n*n, sizeof(double)), *S = allocate(n*n, sizeof(double));
    fill(A, n*n); fill(B, n*n);
    fprintf(stderr, "N=%zu: reference / verification / warmup\n", n);
    reference(n,n,n,A,B,R,S);
    size_t batches[VERSIONS];
    double errors[VERSIONS], timings[VERSIONS][SAMPLES];
    for (int v = first_version; v < VERSIONS; ++v) {
        matmul_fn f = implementations[v].fn;
        for (size_t i = 0; i < n*n; ++i) C[i] = NAN;
        f(n,n,n,A,B,C);
        errors[v] = verify(n*n,n,C,R,S,implementations[v].name);
        f(n,n,n,A,B,C); f(n,n,n,A,B,C);
        /* Batch small matrices until >=10 ms to reduce timer overhead. */
        size_t batch = 1;
        for (;;) {
            double start = now();
            for (size_t i = 0; i < batch; ++i) f(n,n,n,A,B,C);
            double elapsed = now()-start;
            if (elapsed >= 0.010 || batch >= (1u<<20)) break;
            batch *= 2;
        }
        batches[v] = batch;
    }
    for (int sample = 0; sample < SAMPLES; ++sample) {
        int active = VERSIONS-first_version;
        int order[VERSIONS];
        for (int i = 0; i < active; ++i) order[i] = first_version+i;
        for (int i = active-1; i > 0; --i) {
            int j = (int)(random32() % (uint32_t)(i+1));
            int t = order[i]; order[i] = order[j]; order[j] = t;
        }
        for (int pos = 0; pos < active; ++pos) {
            int v = order[pos];
            /* Verification touches the full reference buffers. Rewarm the
             * selected kernel immediately before every measured batch. */
            implementations[v].fn(n,n,n,A,B,C);
            double start = now();
            for (size_t i = 0; i < batches[v]; ++i)
                implementations[v].fn(n,n,n,A,B,C);
            double sec = (now()-start) / (double)batches[v];
            timings[v][sample] = sec;
            double e = verify(n*n,n,C,R,S,implementations[v].name);
            if (e > errors[v]) errors[v] = e;
            fprintf(raw, "%zu,%s,%d,%d,%zu,%.12g\n", n,
                    implementations[v].name, sample+1,pos+1,batches[v],sec);
            fflush(raw);
        }
        fprintf(stderr, "N=%zu: sample %d/%d done\n", n, sample+1, SAMPLES);
    }
    double baseline = 0;
    for (int v = first_version; v < VERSIONS; ++v) {
        qsort(timings[v], SAMPLES, sizeof(double), compare);
        double median = timings[v][SAMPLES/2];
        if (v == first_version) baseline = median;
        printf("%zu,%s,%.9g,%.6g,%.6g,%.9g,%.9g,%.9g\n", n,
               implementations[v].name, median*1e3, 2.0*n*n*n/median/1e9,
               baseline/median, errors[v],timings[v][0]*1e3,timings[v][SAMPLES-1]*1e3);
    }
    fflush(stdout);
    free(A); free(B); free(C); free(R); free(S);
}

int main(int argc, char **argv) {
    const char *program = argv[0];
    self_test();
    if (argc > 1 && !strcmp(argv[1], "--blocking-only")) {
        first_version = 3; ++argv; --argc;
    }
    if (argc == 2 && !strcmp(argv[1], "--test")) return 0;
    if (argc < 3) {
        fprintf(stderr, "Usage: %s [--blocking-only] RAW.csv N [N ...] | --test\n", program); return 1;
    }
    /* Validate all sizes before creating the output file. */
    for (int i = 2; i < argc; ++i) {
        char *end; unsigned long n = strtoul(argv[i], &end, 10);
        if (!*argv[i] || *end || n == 0 || n > 8192) {
            fprintf(stderr, "sizes must be integers in [1,8192]\n"); return 1;
        }
    }
    FILE *raw = fopen(argv[1], "w");
    if (!raw) { perror(argv[1]); return 1; }
    fprintf(raw, "n,implementation,sample,position,batch,seconds_per_call\n");
    printf("n,implementation,median_ms,gflops,%s,max_abs_error,min_ms,max_ms\n",
           first_version ? "speedup_vs_register" : "speedup_vs_naive");
    for (int i = 2; i < argc; ++i) benchmark(strtoul(argv[i],NULL,10), raw);
    if (fclose(raw)) { perror("close"); return 1; }
    return 0;
}
