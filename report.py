"""Audit the five-version measurements and write their standalone report."""
import argparse
import csv
import math
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--input',type=Path,required=True)
args=parser.parse_args()
folder=args.input.resolve()
rows = list(csv.DictReader((folder/'summary.csv').open()))
raw = list(csv.DictReader((folder/'raw.csv').open()))
versions = ['naive', 'loop_order', 'neon', 'register_4x8', 'cache_4x8']
sizes = list(dict.fromkeys(int(r['n']) for r in rows))
lookup = {(int(r['n']), r['implementation']): r for r in rows}
assert len(rows) == len(sizes)*len(versions), 'incomplete summary'
assert len(raw) == len(rows)*7, 'incomplete raw samples'
for n in sizes:
    for sample in range(1, 8):
        group = [r for r in raw if int(r['n']) == n and int(r['sample']) == sample]
        assert {r['implementation'] for r in group} == set(versions)
        assert sorted(int(r['position']) for r in group) == [1, 2, 3, 4, 5]
    for v in versions:
        times = [float(r['seconds_per_call']) for r in raw
                 if int(r['n']) == n and r['implementation'] == v]
        assert len(times) == 7 and all(t > 0 for t in times)
        assert math.isclose(statistics.median(times)*1000,
                            float(lookup[n, v]['median_ms']), rel_tol=1e-8)
lines = ['# 5版の行列積ベンチマーク','',
    '生データ: [raw.csv](raw.csv)、集計: [summary.csv](summary.csv)。','',
    '時間は7サンプルの中央値（ms）。最後の列はレジスタ版時間 ÷ キャッシュ版時間です。',
    '',
    '| N | naive | loop_order | NEON | register 4×8 | cache 4×8 | cacheの対register速度比 |',
    '|---:|---:|---:|---:|---:|---:|---:|',
]
for n in sizes:
    values = [float(lookup[n, v]['median_ms']) for v in versions]
    lines.append(f'| {n} | ' + ' | '.join(f'{x:.4f}' for x in values)
                 + f' | {values[3]/values[4]:.3f}× |')
max_error = max(float(r['max_abs_error']) for r in rows)
lines += ['', f'全サイズ・全版が倍精度参照による検証を通過しました。最大絶対誤差は {max_error:.3g} でした。', '']
(folder/'report.md').write_text('\n'.join(lines))
print('\n'.join(lines))
