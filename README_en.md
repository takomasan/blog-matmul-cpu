# Matrix Multiplication Optimization Benchmarks on Apple M4 (C and Arm NEON)

This project was created using OpenAI's Codex.

The benchmark code accompanies Sections 3.1–3.5 of the article [cpu-matmul](https://takomasan.github.io/en/cpu-matmul/) and uses C, Apple Clang, and Arm NEON.

All implementations compute `C = A * B` using row-major matrices of single-precision floating-point values (`float`). They run on a single thread without BLAS, Accelerate, or OpenMP. They also do not use transposition, packing, explicit prefetching, or automatic selection of implementations based on matrix size.

| Implementation | Article section | Changes |
|---|---|---|
| `naive` | 3.1 | m → n → k. Reads `B` column by column. |
| `loop_order` | 3.2 | m → k → n. Reuses a single element of `A` and accesses `B` and `C` contiguously. |
| `neon` (SIMD) | 3.3 | Uses 128-bit Arm NEON instructions to process four `float` elements at once in the innermost `n` loop. Still loads and stores `C` on every iteration of the `k` loop. |
| `register_4x8` | 3.4 | Keeps a 4 × 8 tile of `C` in eight vector registers. Reuses two vectors from `B` across four output rows. |
| `cache_4x8` | 3.5 | Uses the same 4 × 8 kernel with cache blocking in the surrounding loops, in m0 → n0 → k0 order. MC = 64, NC = 128, KC = 128. |

The `neon` implementation uses Arm NEON intrinsics to express SIMD operations explicitly. Both the register-blocked and cache-blocked implementations also use NEON intrinsics.

The matrix multiplication implementations are in `src/matmul.c`, and the validation and benchmarking code is in `src/bench.c`. The implementations handle dimensions (`M`, `N`, and `K`) that are not multiples of the tile dimensions or SIMD width. For simplicity, elements that fall outside the SIMD groups or full tiles are handled using scalar operations.

## Experimental Overview

All benchmarks were run on a single thread on an Apple M4. The execution times of all five implementations were compared at eight matrix sizes, ranging from 32 × 32 to 2048 × 2048, using the same compiler settings. Additional measurements at 2304 × 2304, 2560 × 2560, and 3072 × 3072 compared the register-blocked and cache-blocked implementations, which share the same 4 × 8 kernel.

## Benchmark Results

The table reports the median execution time in milliseconds across seven samples for each combination of matrix size and implementation. In total, 322 samples were collected across 46 combinations (5 × 8 + 2 × 3). After each sample, every output element was checked against a double-precision reference and verified to be within the error tolerance.

All matrices are square (`N × N`). Speedup is the execution time of `register_4x8` divided by that of `cache_4x8`. Values above 1 indicate that cache blocking was faster. A dash (`—`) indicates that no measurement was taken.

| Matrix size N | naive | loop_order | NEON | register_4x8 | cache_4x8 | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.0180 | 0.0111 | 0.0095 | 0.0015 | 0.0017 | 0.875× |
| 64 | 0.1899 | 0.0736 | 0.0402 | 0.0125 | 0.0138 | 0.909× |
| 128 | 2.0809 | 0.5667 | 0.2867 | 0.1150 | 0.1169 | 0.984× |
| 256 | 20.0850 | 5.1650 | 2.1841 | 0.9807 | 0.9676 | 1.014× |
| 512 | 186.8510 | 39.9080 | 19.0010 | 7.9895 | 7.9295 | 1.008× |
| 1024 | 1687.6490 | 301.4400 | 146.2570 | 64.7580 | 66.4380 | 0.975× |
| 1536 | 5743.6200 | 999.7670 | 473.1200 | 223.3010 | 209.0710 | 1.068× |
| 2048 | 21136.8820 | 2351.9430 | 1111.0060 | 825.6850 | 570.5060 | 1.447× |
| 2304 | — | — | — | 1360.3220 | 716.7530 | 1.898× |
| 2560 | — | — | — | 1913.7650 | 984.5010 | 1.944× |
| 3072 | — | — | — | 6579.0000 | 1792.2120 | 3.671× |

Compared with register blocking, cache blocking increased execution time by about 2.6% at `N = 1024`. At `N = 2048` and `N = 3072`, however, it achieved speedups of approximately 1.45× and 3.67×, respectively.

## Running the Benchmarks

Use a Mac with Apple Silicon and Apple Clang.

```sh
make test       # Validate all five implementations on 46 matrix shapes against a double-precision reference
make sanitize   # Run the same tests with AddressSanitizer and UndefinedBehaviorSanitizer
make bench      # 32 64 128 256 512 1024 1536 2048
make assembly   # Generate build/matmul.s
```

Use `SIZES` to specify the matrix sizes to benchmark.

```sh
make bench SIZES='64 256 1024'
# Specify a custom output path (the summary CSV is written to stdout)
mkdir -p experiments/runs/custom/baseline
./build/bench experiments/runs/custom/baseline/raw.csv 64 256 1024 > experiments/runs/custom/baseline/summary.csv
python3 report.py --input experiments/runs/custom/baseline
```

`make bench` saves the raw data, summary CSV, and report in `experiments/runs/<timestamp>/baseline/`. Set `BENCH_OUT` to change the output directory. Existing CSV files are not overwritten.

Benchmark results, figures, and logs are stored in a separate directory for each run. The `experiments/` directory is excluded from version control.

## Compiler Settings

All five matrix multiplication implementations are defined in the same translation unit and built with the same compiler settings. Link-time optimization (LTO) is disabled.

```text
clang -std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wpedantic \
  -ffp-contract=fast -fno-vectorize -fno-slp-vectorize \
  src/matmul.c src/bench.c -o build/bench
```

To isolate the effects of the optimizations, the default build disables compiler auto-vectorization and uses NEON intrinsics for explicit SIMD operations. For comparison, benchmarks with auto-vectorization enabled can be run using a separate output directory.

```sh
clang -std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wpedantic \
  -ffp-contract=fast src/matmul.c src/bench.c -o build/bench-auto
mkdir -p experiments/runs/auto/baseline
./build/bench-auto experiments/runs/auto/baseline/raw.csv 64 256 1024 > experiments/runs/auto/baseline/summary.csv
```

All implementations use fused multiply-add (FMA): `fmaf` for scalar operations and `vfmaq_n_f32` for NEON SIMD operations. This avoids conflating the performance gains from SIMD with those from FMA. The `-ffast-math` flag is not used.

## Correctness Validation

- Inputs are generated using a reproducible pseudorandom sequence, with both positive and negative values (approximately −1 to 1).
- An independent double-precision implementation with m → k → n loop order computes the reference values and `S = Σ |a*b|`.
- Each output element is checked against an error tolerance based on the bound `γK * S` for sequential accumulation using FMA, with additional allowances for rounding errors in the double-precision reference and a small absolute error. Here, `γK = K*u/(1-K*u)` and `u = FLT_EPSILON/2`. Bitwise agreement is not required.
- The standard tests cover zero-sized dimensions (including `K = 0`), single-element matrices, rectangular matrices, dimensions near the 4 × 8 and 64 × 128 × 128 tile boundaries, and randomly generated small matrix shapes. The output matrix is filled with `NaN` before each implementation is called to detect missing writes or unintended dependence on previous values of `C`.
- At every benchmark size, all output elements are validated before timing and after each measured sample. A validation failure causes the program to exit with a nonzero status. Reference computation and validation are excluded from the timing.

Validation is limited to ordinary finite inputs. It does not exhaustively test numerical behavior involving NaN, Inf, or extreme overflow or underflow.

## Benchmark Methodology

After warm-up, the execution order of the implementations is randomized, and the median of seven samples is reported. Timings exclude memory allocation, input generation, reference computation, and correctness validation. They include zero-initialization of the output matrix where required by the implementation.

## Reproducing All Benchmarks

```sh
python3 run_benchmarks.py
# Specify a custom output directory (must be empty)
python3 run_benchmarks.py --out experiments/runs/my-run
```

This runs correctness tests, sanitizer tests, benchmarks for all five implementations, and additional fixed-tile benchmarks at larger matrix sizes, in that order. Benchmark results and run settings are saved in the output directory.

## Additional Fixed-Tile Benchmarks and Combined Results

```sh
# After the full benchmark run, combine the main and additional results into one table and figure
uv run --with matplotlib==3.11.2 python plot_blocking.py --input experiments/runs/my-run/cache-study
# Run only the fixed-tile benchmarks
python3 experiments.py --out experiments/runs/my-blocking/cache-study
```

The fixed-tile benchmarks compare `register_4x8` and `cache_4x8`. `plot_blocking.py` saves a combined report and `combined.csv` in the run directory, and figures in the `figures/` subdirectory of the additional benchmark directory.

## Tile Size Search (Optional)

To run a tile size search, explicitly pass the `--search` flag.

```sh
make experiment-test experiment-sanitize
python3 experiments.py --search --out experiments/runs/my-search
uv run --with matplotlib==3.11.2 python plot_experiments.py --input experiments/runs/my-search
```

The search evaluates tile sizes on 2048 × 2048 matrices and uses the configuration with the lowest median execution time to benchmark other matrix sizes. Summary results and figures are saved in the specified output directory.

## CPU Counter Profiling

CPU counter profiling can be run separately after the timing measurements in tile size search mode have finished. These tools profile the kernel that accepts tile dimensions at runtime. They require Xcode/Instruments and the permissions needed to run the profiler.

```sh
make build/experiments-profile
python3 profile_counters.py --study experiments/runs/my-search --sizes 128 --seconds 3
python3 profile_counters.py --study experiments/runs/my-search --sizes 1024 2048 3072 --seconds 6
python3 summarize_counters.py --study experiments/runs/my-search
uv run --with matplotlib==3.11.2 python plot_experiments.py --input experiments/runs/my-search
```

The target program is recorded using CPU Counters / Instruction Processing. Only the `matmul_profile` signpost intervals are included in the summary, excluding initialization and warm-up. The configuration is in `config/cpu-counters.json`. CSV, XML, and trace files are saved in the `counters/` subdirectory of the directory specified by `--study`.
