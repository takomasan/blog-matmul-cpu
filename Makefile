CC = clang
COMMON = -std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wpedantic -ffp-contract=fast
CFLAGS = $(COMMON) -fno-vectorize -fno-slp-vectorize
SIZES ?= 32 64 128 256 512 1024 1536 2048
RUN_DIR := experiments/runs/$(shell date +%Y%m%d-%H%M%S)
BENCH_OUT ?= $(RUN_DIR)/baseline

.PHONY: all test sanitize bench clean assembly
all: build/bench
build:
	mkdir -p build
build/bench: src/matmul.c src/bench.c src/matmul.h src/bench_common.h Makefile | build
	$(CC) $(CFLAGS) src/matmul.c src/bench.c -o $@
test: build/bench
	./build/bench --test
sanitize: | build
	$(CC) -std=c11 -O1 -g -mcpu=apple-m4 -fno-vectorize -fno-slp-vectorize -ffp-contract=fast -Wall -Wextra -Wpedantic -fsanitize=address,undefined src/matmul.c src/bench.c -o build/bench-sanitize
	./build/bench-sanitize --test
bench: build/bench
	mkdir -p "$(BENCH_OUT)"
	test ! -e "$(BENCH_OUT)/raw.csv" && test ! -e "$(BENCH_OUT)/summary.csv"
	./build/bench "$(BENCH_OUT)/raw.csv" $(SIZES) > "$(BENCH_OUT)/summary.csv"
	python3 report.py --input "$(BENCH_OUT)"
assembly: | build
	$(CC) $(CFLAGS) -S src/matmul.c -o build/matmul.s
clean:
	rm -rf build

build/experiments: src/matmul.c src/experiments.c src/matmul.h src/bench_common.h Makefile | build
	$(CC) $(CFLAGS) -g src/matmul.c src/experiments.c -o $@
.PHONY: experiment-test experiment-sanitize experiments
EXPERIMENT_OUT ?= $(RUN_DIR)/cache-study
experiment-test: build/experiments
	./build/experiments --test
experiment-sanitize: | build
	$(CC) -std=c11 -O1 -g -mcpu=apple-m4 -fno-vectorize -fno-slp-vectorize -ffp-contract=fast -Wall -Wextra -Wpedantic -fsanitize=address,undefined src/matmul.c src/experiments.c -o build/experiments-sanitize
	./build/experiments-sanitize --test
experiments: build/experiments
	python3 experiments.py --out $(EXPERIMENT_OUT)
build/experiments-profile: src/matmul.c src/experiments.c src/matmul.h src/bench_common.h Makefile | build
	$(CC) $(CFLAGS) -g src/matmul.c src/experiments.c -o $@
build/bench-extended: src/matmul.c src/bench.c src/matmul.h src/bench_common.h Makefile | build
	$(CC) $(CFLAGS) src/matmul.c src/bench.c -o $@
