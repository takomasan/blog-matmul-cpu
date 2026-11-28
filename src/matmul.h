#ifndef MATMUL_H
#define MATMUL_H
#include <stddef.h>

/* Row-major, contiguous, non-overlapping buffers; C = A * B (not +=).
 * A: M x K, B: K x N, C: M x N. All sizes may be zero.
 * row-majorの添字は「行番号×列数+列番号」。パディングなしで各行を格納する。 */
typedef void (*matmul_fn)(size_t M, size_t N, size_t K,
                          const float *A, const float *B, float *C);
typedef struct { const char *name; matmul_fn fn; } implementation;
extern const implementation implementations[5];
/* Runtime tile sizes must be positive. Setting mc=M, nc=N, kc=K for
 * positive dimensions reproduces the unblocked register traversal. */
void matmul_tiled(size_t M, size_t N, size_t K, const float *A,
                  const float *B, float *C, size_t mc, size_t nc, size_t kc);
#ifndef MC
#define MC 64
#endif
#ifndef NC
#define NC 128
#endif
#ifndef KC
#define KC 128
#endif
#endif
