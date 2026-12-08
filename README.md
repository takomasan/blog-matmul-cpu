# Apple M4 + C + Arm NEONによる行列積最適化ベンチマーク

このプロジェクトは、OpenAIのCodexを用いて作成しました。

記事「[cpu-matmul](https://takomasan.github.io/ja/cpu-matmul/)」の3.1〜3.5に対応する、C、Apple Clang、Arm NEONを用いた実験用コードです。

すべての実装で、単精度浮動小数点数（`float`）を用い、行優先（row-major）形式の行列積 `C = A * B` を計算します。計算は単一スレッドで行い、BLAS、Accelerate、OpenMPは使用しません。また、転置、パッキング、プリフェッチ、行列サイズに応じた実装の自動切り替えも行いません。

| 実装 | 記事 | 変更点 |
|---|---|---|
| `naive` | 3.1 | m → n → k。Bを列方向に読み込む |
| `loop_order` | 3.2 | m → k → n。Aの1要素を再利用し、BとCに連続してアクセスする |
| `neon`（SIMD） | 3.3 | Arm NEONの128ビットSIMD命令を用い、最内側のnループで`float`型の4要素を同時に処理する。kの各反復におけるCの読み書きは残る |
| `register_4x8` | 3.4 | Cの4行×8列を8本のベクトルレジスタに保持する。Bの2本のベクトルを4行で共有する |
| `cache_4x8` | 3.5 | 同じ4×8カーネルを用い、その外側のループをm0 → n0 → k0の順にブロック化する。MC=64, NC=128, KC=128 |

`neon` は、Arm NEONの組み込み関数（intrinsics）を用いてSIMD演算を明示的に記述した実装です。レジスタブロッキング版とキャッシュブロッキング版でも、NEONによるSIMD演算を使用します。

行列積の実装は `src/matmul.c`、検証と測定のコードは `src/bench.c` にあります。M、N、Kがタイル寸法やSIMD幅の倍数でない場合にも対応しています。実装は `src/matmul.c`、検証と測定は `src/bench.c` にあります。行列の各次元（M、N、K）がタイル寸法やSIMD幅の倍数でない場合にも対応しています。ただし、SIMDやブロッキングで処理しきれない部分は、実装を簡潔にするためにスカラー演算で処理します。

## 実験の概要

Apple M4上で単一スレッドによる測定を行い、32×32から2048×2048までの8種類の行列サイズについて、上記5種類の実装の実行時間を同一のコンパイル条件で比較しました。さらに、2304×2304、2560×2560、3072×3072については、同じ4×8カーネルを用いるレジスタブロッキング版とキャッシュブロッキング版を追加で測定しました。

## ベンチマーク結果

表に示す実行時間は、行列サイズと実装の組み合わせごとに測定した7サンプルの中央値（ms）です。5実装×8サイズと追加の2実装×3サイズの計46通りについて、それぞれ7サンプル、合計322サンプルを測定しました。各サンプルの測定後に出力の全要素を倍精度の参照値と比較し、すべての要素が許容誤差の範囲内であることを確認しました。

行列はいずれも N×N の正方行列です。速度比は、レジスタブロッキング版の実行時間をキャッシュブロッキング版の実行時間で割った値であり、1より大きいほどキャッシュブロッキング版が高速であることを示します。`—` は未測定を表します。

| 行列サイズ N | naive | loop_order | NEON | register_4x8 | cache_4x8 | 速度比 |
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

キャッシュブロッキング版は、レジスタブロッキング版と比較して、1024×1024では実行時間が約2.6%長くなりました。一方、2048×2048では約1.45倍、3072×3072では約3.67倍の処理速度が得られました。

## 実行方法

Apple Silicon搭載のMacとApple Clangを使用します。

```sh
make test       # 46種類の行列形状について5種類の実装を倍精度の参照値で検証
make sanitize   # AddressSanitizer / UndefinedBehaviorSanitizerを用いて同じ検証を実行
make bench      # 32 64 128 256 512 1024 1536 2048
make assembly   # build/matmul.s を生成
```

測定対象の行列サイズは `SIZES` で指定できます。

```sh
make bench SIZES='64 256 1024'
# 出力先を個別に指定する場合（標準出力には集計CSVが出力される）
mkdir -p experiments/runs/custom/baseline
./build/bench experiments/runs/custom/baseline/raw.csv 64 256 1024 > experiments/runs/custom/baseline/summary.csv
python3 report.py --input experiments/runs/custom/baseline
```

`make bench` は `experiments/runs/<実行日時>/baseline/` に生データ、集計CSV、レポートを保存します。出力先は `BENCH_OUT` で変更できます。既存のCSVファイルは上書きしません。

測定結果、図、ログは実行ごとに個別のディレクトリに保存します。`experiments/` はGitの管理対象外です。

## コンパイル条件

5種類の実装は、同一の翻訳単位にまとめ、同一のコンパイル条件でビルドしています。LTOは使用しません。

```text
clang -std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wpedantic \
  -ffp-contract=fast -fno-vectorize -fno-slp-vectorize \
  src/matmul.c src/bench.c -o build/bench
```

各最適化手法の効果を比較するため、デフォルトのビルドではコンパイラによる自動ベクトル化を無効にし、NEONの組み込み関数による明示的なSIMD演算を使用しています。自動ベクトル化を有効にした場合の比較測定も、別の出力先を指定して実行できます。

```sh
clang -std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wpedantic \
  -ffp-contract=fast src/matmul.c src/bench.c -o build/bench-auto
mkdir -p experiments/runs/auto/baseline
./build/bench-auto experiments/runs/auto/baseline/raw.csv 64 256 1024 > experiments/runs/auto/baseline/summary.csv
```

すべての実装でFMAを使用します。スカラー演算には `fmaf`、NEONによるSIMD演算には `vfmaq_n_f32` を使用します。これにより、SIMDの導入による効果とFMAの導入による効果が混在することを避けています。`-ffast-math` は使用していません。

## 正しさの検証

- 再現可能な疑似乱数を用いて、正負の値を含む入力データ（約−1〜1）を生成します。
- 検証対象とは独立した倍精度のm → k → n実装を用いて、参照値と `S = Σ |a*b|` を計算します。
- 出力の全要素について、参照値との差が、FMAによる逐次累積の誤差限界 `γK * S` に倍精度の参照値の丸め誤差分と微小な絶対誤差の余裕を加えた許容範囲内に収まることを確認します。ここで、`γK = K*u/(1-K*u)`、`u = FLT_EPSILON/2` です。ビット単位での一致は要求しません。
- 通常の検証では、次元の大きさが0の場合、K=0の場合、1要素の行列、長方形の行列、4×8および64×128×128のタイル寸法の境界付近、ランダムに生成した小さな行列形状を対象とします。出力行列をあらかじめNaNで埋めてから各実装を呼び出すことで、出力要素への書き込み漏れや、出力行列Cの以前の値への依存も検出します。
- ベンチマークの全サイズについても、測定前および各サンプルの測定後に出力の全要素を検証します。検証に失敗した場合は、非ゼロの終了コードで終了します。参照値の計算と検証に要する時間は、実行時間の測定に含めません。

検証対象は有限の通常の数値を入力とする場合に限ります。NaN、Inf、極端なオーバーフローやアンダーフローを含む数値演算の網羅的な検証は行っていません。

## 測定方法

ウォームアップ後に各実装の実行順序をランダム化し、7サンプルの中央値を集計します。メモリの確保、入力データの生成、参照値の計算、正しさの検証に要する時間は測定に含めません。ただし、各実装で必要となる出力行列のゼロ初期化に要する時間は測定に含めます。

## 全ベンチマークの再実行

```sh
python3 run_benchmarks.py
# 出力先を指定する場合（空のディレクトリを指定）
python3 run_benchmarks.py --out experiments/runs/my-run
```

正しさの検証、サニタイザーによる検証、5種類の実装の測定、大きな行列サイズでの固定タイルによる追加測定を順に実行します。測定結果や実行条件は、出力先のディレクトリに保存します。

## 固定タイルによる追加測定と結果の統合

```sh
# 全ベンチマークの終了後、5種類の実装の測定結果と大きな行列サイズでの追加測定結果を同じ表と図にまとめる
uv run --with matplotlib==3.11.2 python plot_blocking.py --input experiments/runs/my-run/cache-study
# 固定タイルによる測定のみを実行する場合
python3 experiments.py --out experiments/runs/my-blocking/cache-study
```

タイル寸法を固定した測定では、`register_4x8` と `cache_4x8` を比較します。`plot_blocking.py` は、実行ディレクトリに統合レポートと `combined.csv` を保存し、追加測定ディレクトリ内の `figures/` に図を保存します。

## タイル寸法の探索（任意）

タイル寸法の探索を行う場合に限り、明示的に `--search` を指定します。

```sh
make experiment-test experiment-sanitize
python3 experiments.py --search --out experiments/runs/my-search
uv run --with matplotlib==3.11.2 python plot_experiments.py --input experiments/runs/my-search
```

2048×2048の行列でタイル寸法を探索し、実行時間の中央値が最小となったタイル寸法を用いて、ほかの行列サイズでも測定を行います。集計結果と図は、指定した出力先に保存します。

## CPU Countersによる測定

タイル寸法の探索モードで実行時間の測定が完了した後に、別途実行できます。タイル寸法を実行時に指定するカーネルのプロファイリング用の補助ツールです。Xcode/Instrumentsおよびプロファイラの実行に必要な権限が必要です。

```sh
make build/experiments-profile
python3 profile_counters.py --study experiments/runs/my-search --sizes 128 --seconds 3
python3 profile_counters.py --study experiments/runs/my-search --sizes 1024 2048 3072 --seconds 6
python3 summarize_counters.py --study experiments/runs/my-search
uv run --with matplotlib==3.11.2 python plot_experiments.py --input experiments/runs/my-search
```

対象プログラムの実行をCPU Counters / Instruction Processingで記録し、初期化とウォームアップを除いた `matmul_profile` のsignpost区間のみを集計します。設定は `config/cpu-counters.json` にあり、CSV、XML、traceファイルは `--study` で指定したディレクトリ内の `counters/` に保存します。
