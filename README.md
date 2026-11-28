# Mac M4 + C + Arm NEONによる行列積最適化ベンチマーク

このプロジェクトは、OpenAIのCodexを用いて作成しました。

記事「cpu-matmul」の3.1〜3.5に対応する、C + Apple Clang + Arm NEONの実験用コードです。

すべての実装が単精度 `float`、row-majorの `C = A * B` を計算します。単一スレッドで、BLAS・Accelerate・OpenMPは使いません。転置、パッキング、プリフェッチ、サイズによる実装の自動切替も入れていません。

| 実装 | 記事 | 変更点 |
|---|---|---|
| `naive` | 3.1 | m → n → k。Bを列方向に読む |
| `loop_order` | 3.2 | m → k → n。Aの1要素を使い回し、BとCを連続アクセス |
| `neon`（SIMD） | 3.3 | Arm NEONの128bit SIMD命令で、内側のnを`float`4要素ずつ処理。kごとのCの読み書きは残る |
| `register_4x8` | 3.4 | Cの4行×8列を8本のベクトルレジスタに保持。Bの2本のベクトルを4行で共有 |
| `cache_4x8` | 3.5 | 同じ4×8カーネルの外側をm0 → n0 → k0で分割。MC=64, NC=128, KC=128 |

`neon`は、Arm NEONのintrinsicを使ってSIMD演算を明示した実装です。register blockingとcache blockingも、NEONによるSIMD演算を使います。

実装は `src/matmul.c`、検証と計測は `src/bench.c` にあります。M、N、Kがタイル幅やSIMD幅の倍数でない場合も処理します。未完成タイルは簡潔さを優先してスカラーで計算するため、端数の多い形状の性能を最適化したコードではありません。

## 実験の概要

Apple M4の単一スレッドで、32×32から2048×2048までの8種類の行列サイズを使い、上記5種類の実装の実行時間を同じコンパイル条件で比較しました。2304×2304、2560×2560、3072×3072では、同じ4×8カーネルを使うレジスタブロッキング版とキャッシュブロッキング版を追加測定しました。

## ベンチマーク結果

表の実行時間は、行列サイズと実装の組み合わせごとに測った7サンプルの中央値（ms）です。5実装×8サイズと追加の2実装×3サイズで計46通りあり、7サンプルずつで計322サンプルです。各サンプルの計測後に、出力の全要素を倍精度の参照値と照合し、すべて誤差の許容範囲内でした。

行列の形状は N×N です。速度比はレジスタブロッキング版の時間をキャッシュブロッキング版の時間で割った値です。`—` は未計測です。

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

キャッシュブロッキング版はレジスタブロッキング版に比べ、1024×1024では実行時間が約2.6%長く、2048×2048では約1.45倍、3072×3072では約3.67倍の速度でした。

## 実行

Apple SiliconのMacとApple Clangで実行します。

```sh
make test       # 倍精度参照値で46形状×5種類の実装を検証
make sanitize   # AddressSanitizer / UndefinedBehaviorSanitizerで同じ検証
make bench      # 32 64 128 256 512 1024 1536 2048
make assembly   # build/matmul.s を生成
```

測定対象は `SIZES` で絞れます。

```sh
make bench SIZES='64 256 1024'
# 別ファイルに保存する場合（stdoutが集計CSV）
mkdir -p experiments/runs/custom/baseline
./build/bench experiments/runs/custom/baseline/raw.csv 64 256 1024 > experiments/runs/custom/baseline/summary.csv
python3 report.py --input experiments/runs/custom/baseline
```

`make bench` は `experiments/runs/<実行日時>/baseline/` に生データ・集計CSV・レポートを保存します。`BENCH_OUT` で出力先を指定できます。既存のCSVは上書きしません。

実測結果・図・ログは各実行ディレクトリに保存します。`experiments/` は Git の管理対象外です。

## コンパイル条件

5種類の実装を同じ翻訳単位・同じ条件でビルドしています。LTOは使いません。

```text
clang -std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wpedantic \
  -ffp-contract=fast -fno-vectorize -fno-slp-vectorize \
  src/matmul.c src/bench.c -o build/bench
```

実装ごとの最適化を比較するため、既定のビルドでは自動ベクトル化を無効にし、明示的なNEON intrinsicを有効にしています。自動ベクトル化を有効にした比較も別の出力先で実行できます。

```sh
clang -std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wpedantic \
  -ffp-contract=fast src/matmul.c src/bench.c -o build/bench-auto
mkdir -p experiments/runs/auto/baseline
./build/bench-auto experiments/runs/auto/baseline/raw.csv 64 256 1024 > experiments/runs/auto/baseline/summary.csv
```

全段階でFMAを使用します。スカラー演算には `fmaf`、NEONによるSIMD演算には `vfmaq_n_f32` を使います。これによりSIMD導入とFMA導入を混同しません。`-ffast-math` は使っていません。

## 正しさの確認

- 決定的な乱数で正負の入力を生成します（約-1〜1）。
- 独立した倍精度のm → k → n実装で参照値と `S = Σ |a*b|` を計算します。
- 全要素を検査し、FMAによる逐次累積の誤差限界 `γK * S` に倍精度参照の丸め誤差分と微小な絶対誤差余裕を加えた範囲で一致することを確認します。`γK = K*u/(1-K*u)`、`u = FLT_EPSILON/2` です。ビット一致を要求する検証ではありません。
- 通常検証には0次元、K=0、1要素、長方形、4×8および64×128×128の境界前後、ランダムな小形状を含めます。出力をNaNで埋めてから呼び、書き忘れや前回のCへの依存も検出します。
- ベンチマークの全サイズについても、測定前と各サンプル後に全要素を検証します。検証失敗時は非ゼロ終了します。参照計算と検証は計測に含めません。

検証の範囲は有限の通常値の入力です。NaN、Inf、極端なオーバーフローやアンダーフローを含む数値演算の網羅的な検証ではありません。

## 測定方法

ウォームアップ後に実装の実行順をシャッフルし、7サンプルの中央値を集計します。メモリ確保、入力生成、参照計算、正しさの検証は計時外です。各実装で必要な出力のゼロ初期化は計時に含めます。

## 全ベンチマークの再実行

```sh
python3 run_benchmarks.py
# 出力先を明示する場合（空のディレクトリを指定）
python3 run_benchmarks.py --out experiments/runs/my-run
```

正しさの検証、サニタイザー検証、5種類の実装の測定、大行列での固定タイルの追加測定を順に実行します。結果や実行条件は出力先に保存します。

## 固定タイルの追加測定と統合表示

```sh
# 全ベンチマーク終了後、5種類の実装の測定結果と大行列の追加測定結果を同じ表・図にまとめる
uv run --with matplotlib==3.11.2 python plot_blocking.py --input experiments/runs/my-run/cache-study
# 単独で固定タイルを測定する場合
python3 experiments.py --out experiments/runs/my-blocking/cache-study
```

固定タイルの測定では `register_4x8` と `cache_4x8` を比較します。`plot_blocking.py` は実行ディレクトリに統合レポートと `combined.csv` を、追加測定ディレクトリの `figures/` に図を保存します。

## タイル探索（任意）

探索が必要な場合だけ、明示的に `--search` を指定します。

```sh
make experiment-test experiment-sanitize
python3 experiments.py --search --out experiments/runs/my-search
uv run --with matplotlib==3.11.2 python plot_experiments.py --input experiments/runs/my-search
```

2048でタイル寸法を探索し、中央値が最小の寸法で別のサイズを測定します。集計と図は指定した出力先に保存します。

## CPU Counters

タイル探索モードの時間測定の完了後に別途実行できます。実行時タイル指定カーネルを記録する補助ツールです。Xcode/Instrumentsとプロファイラの実行権限が必要です。

```sh
make build/experiments-profile
python3 profile_counters.py --study experiments/runs/my-search --sizes 128 --seconds 3
python3 profile_counters.py --study experiments/runs/my-search --sizes 1024 2048 3072 --seconds 6
python3 summarize_counters.py --study experiments/runs/my-search
uv run --with matplotlib==3.11.2 python plot_experiments.py --input experiments/runs/my-search
```

対象プログラムをCPU Counters / Instruction Processingで記録し、初期化とウォームアップを除いた `matmul_profile` signpost区間だけを集計します。設定は `config/cpu-counters.json` にあり、CSV・XML・trace は `--study` で指定したディレクトリの `counters/` に保存します。
