#include "matmul.h"
#include <arm_neon.h>
#include <math.h>
#include <string.h>

/* row-major: 各行を順に並べた1次元float配列を使う。
 * AはM×Kなので A[m,k] = A[m*K+k]、行の間隔はK要素。
 * BはK×Nなので B[k,n] = B[k*N+n]、行の間隔はN要素。
 * CはM×Nなので C[m,n] = C[m*N+n]、行の間隔はN要素。
 * 列添字を1増やすと隣の要素へ進む。転置やパッキングは行わない。 */

static size_t minz(size_t a, size_t b) { return a < b ? a : b; }

/* naiveな実装: m → n → kの3重ループ*/
static void naive(size_t M, size_t N, size_t K,
                  const float *restrict A, const float *restrict B,
                  float *restrict C) {
    for (size_t m = 0; m < M; ++m)
        for (size_t n = 0; n < N; ++n) {
            float sum = 0;
            for (size_t k = 0; k < K; ++k)
                sum = fmaf(A[m*K+k], B[k*N+n], sum);
            C[m*N+n] = sum;
        }
}

/* ループ順序変更: m → k → nに変更し、Aの1要素を再利用 */
static void reordered(size_t M, size_t N, size_t K,
                      const float *restrict A, const float *restrict B,
                      float *restrict C) {
    memset(C, 0, M*N*sizeof(*C));
    for (size_t m = 0; m < M; ++m)
        for (size_t k = 0; k < K; ++k) {
            float a = A[m*K+k];
            for (size_t n = 0; n < N; ++n)
                C[m*N+n] = fmaf(a, B[k*N+n], C[m*N+n]);
        }
}

/* neon（SIMD）: n方向の連続したfloat4要素をNEONのSIMDで処理。
 * vld1q_f32(B+k*N+n)はB[k,n]〜B[k,n+3]をまとめて読む。 */
static void simd(size_t M, size_t N, size_t K,
                 const float *restrict A, const float *restrict B,
                 float *restrict C) {
    memset(C, 0, M*N*sizeof(*C));
    for (size_t m = 0; m < M; ++m)
        for (size_t k = 0; k < K; ++k) {
            float a = A[m*K+k];
            size_t n = 0;
            for (; n + 4 <= N; n += 4) {
                float32x4_t b = vld1q_f32(B+k*N+n);
                float32x4_t c = vld1q_f32(C+m*N+n);
                vst1q_f32(C+m*N+n, vfmaq_n_f32(c, b, a));
            }
            for (; n < N; ++n)
                C[m*N+n] = fmaf(a, B[k*N+n], C[m*N+n]);
        }
}

/* 記事3.4のR×Wレジスタタイルを4×8として実装した共通カーネル。
 * Eight independent accumulators. B's two vectors serve all four rows.
 * The register and cache variants share this exact microkernel.
 * first=1 starts at zero, otherwise resumes the previous KC chunk. */
static inline void tile4x8(size_t N, size_t K, size_t kb, size_t ke,
                           const float *A, const float *B, float *C,
                           int first) {
#define INIT(r, s) float32x4_t c##r##s = first ? vdupq_n_f32(0) : vld1q_f32(C+(r)*N+(s)*4)
    INIT(0,0); INIT(0,1); INIT(1,0); INIT(1,1);
    INIT(2,0); INIT(2,1); INIT(3,0); INIT(3,1);
#undef INIT
    for (size_t k = kb; k < ke; ++k) {
        float32x4_t b0 = vld1q_f32(B+k*N);
        float32x4_t b1 = vld1q_f32(B+k*N+4);
#define UPDATE(r) c##r##0 = vfmaq_n_f32(c##r##0, b0, A[(r)*K+k]); \
                  c##r##1 = vfmaq_n_f32(c##r##1, b1, A[(r)*K+k])
        UPDATE(0); UPDATE(1); UPDATE(2); UPDATE(3);
#undef UPDATE
    }
#define STORE(r) vst1q_f32(C+(r)*N, c##r##0); vst1q_f32(C+(r)*N+4, c##r##1)
    STORE(0); STORE(1); STORE(2); STORE(3);
#undef STORE
}

/* タイルも元のrow-major配列上で計算する。行の間隔K/Nは変えない。
 * A+m*KはAのm行目、B+nはBの0行n列目、C+m*N+nはCのm行n列目。
 * Incomplete tiles use a scalar fallback, including partial K chunks. */
static inline void region(size_t N, size_t K, size_t mb, size_t me,
                          size_t nb, size_t ne, size_t kb, size_t ke,
                          const float *A, const float *B, float *C) {
    for (size_t m = mb; m < me; m += 4)
        for (size_t n = nb; n < ne; n += 8) {
            if (m+4 <= me && n+8 <= ne)
                tile4x8(N, K, kb, ke, A+m*K, B+n, C+m*N+n, kb == 0);
            else
                for (size_t i = m; i < minz(m+4, me); ++i)
                    for (size_t j = n; j < minz(n+8, ne); ++j) {
                        float sum = kb == 0 ? 0 : C[i*N+j];
                        for (size_t k = kb; k < ke; ++k)
                            sum = fmaf(A[i*K+k], B[k*N+j], sum);
                        C[i*N+j] = sum;
                    }
        }
}

/* register_4x8(レジスタブロッキング): 4×8の出力をレジスタに保持し、K全体を累積。
 * 各タイルの計算が完了してからCへ書き戻す。 */
static void registers(size_t M, size_t N, size_t K,
                       const float *restrict A, const float *restrict B,
                       float *restrict C) {
    if (K == 0) { memset(C, 0, M*N*sizeof(*C)); return; }
    region(N, K, 0, M, 0, N, 0, K, A, B, C);
}

_Static_assert(MC > 0 && NC > 0 && KC > 0, "positive cache tiles required");
/* cache_4x8(キャッシュブロッキング): register blockingの外側をMC/NC/KCで分割。
 * KCごとの途中結果はCに保存し、次のKC区間で読み込んで累積を再開する。 */
static void cache(size_t M, size_t N, size_t K,
                   const float *restrict A, const float *restrict B,
                   float *restrict C) {
    if (K == 0) { memset(C, 0, M*N*sizeof(*C)); return; }
    for (size_t m = 0; m < M; m += MC)
        for (size_t n = 0; n < N; n += NC)
            for (size_t k = 0; k < K; k += KC)
                region(N, K, m, minz(m+MC, M), n, minz(n+NC, N),
                       k, minz(k+KC, K), A, B, C);
}

const implementation implementations[5] = {
    {"naive", naive}, {"loop_order", reordered}, {"neon", simd},
    {"register_4x8", registers}, {"cache_4x8", cache}
};

/* キャッシュブロッキングのタイル寸法を実行時に指定できる、探索・比較用の補助実装。
 * One compiled path for the experiment's unblocked, MN-only, and MNK
 * configurations. No packing, transposition, or size-specific dispatch. */
void matmul_tiled(size_t M, size_t N, size_t K,
                  const float *restrict A, const float *restrict B,
                  float *restrict C, size_t mc, size_t nc, size_t kc) {
    if (K == 0) { memset(C, 0, M*N*sizeof(*C)); return; }
    for (size_t m = 0; m < M; m += mc)
        for (size_t n = 0; n < N; n += nc)
            for (size_t k = 0; k < K; k += kc)
                region(N, K, m, minz(m+mc, M), n, minz(n+nc, N),
                       k, minz(k+kc, K), A, B, C);
}
