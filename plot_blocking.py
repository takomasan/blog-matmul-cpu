"""Show the five-version results and fixed blocking extension in one report."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--input',type=Path,required=True)
args=parser.parse_args()
folder=args.input.resolve(); run=folder.parent
meta=json.loads((folder/'metadata.json').read_text())
assert meta['kind']=='fixed_blocking' and 'completed_at' in meta
for path,digest in meta['source_sha256'].items():
    assert hashlib.sha256((folder/'source'/path).read_bytes()).hexdigest()==digest,path

def load(folder,versions):
    rows=list(csv.DictReader((folder/'summary.csv').open()))
    raw=list(csv.DictReader((folder/'raw.csv').open()))
    assert len(raw)==7*len(rows)
    keys={(int(r['n']),r['implementation']) for r in rows}
    assert len(keys)==len(rows)
    for r in rows:
        n=int(r['n']); v=r['implementation']
        samples=[s for s in raw if int(s['n'])==n and s['implementation']==v]
        assert len(samples)==7 and {int(s['sample']) for s in samples}==set(range(1,8))
        times=[float(s['seconds_per_call'])*1000 for s in samples]
        assert all(t>0 for t in times)
        for actual,field in [(statistics.median(times),'median_ms'),(min(times),'min_ms'),(max(times),'max_ms')]:
            assert math.isclose(actual,float(r[field]),rel_tol=1e-8)
    for n in {int(r['n']) for r in rows}:
        assert {r['implementation'] for r in rows if int(r['n'])==n}==set(versions)
        for sample in range(1,8):
            group=[s for s in raw if int(s['n'])==n and int(s['sample'])==sample]
            assert {s['implementation'] for s in group}==set(versions)
            assert sorted(int(s['position']) for s in group)==list(range(1,len(versions)+1))
    return rows,raw

versions=['naive','loop_order','neon','register_4x8','cache_4x8']
extra,extra_raw=load(folder,versions[3:])
baseline=run/'baseline'
base,base_raw=load(baseline,versions) if (baseline/'summary.csv').exists() else ([],[])
if base:
    initial=json.loads((run/'metadata.json').read_text())
    for p in ['src/matmul.c','src/matmul.h','src/bench_common.h']:
        assert initial['source_sha256'][p]==meta['source_sha256'][p], 'kernel changed: '+p
    # The harness gets a selector; kernel compilation flags and input files
    # are exactly the same. Only the executable output filename differs.
    a=next(s.split() for s in (run/'validation.log').read_text().splitlines() if s.startswith('clang ') and s.endswith('-o build/bench'))
    b=next(s.split() for s in (folder/'build.log').read_text().splitlines() if s.startswith('clang ') and s.endswith('-o build/bench-extended'))
    assert a[:a.index('-o')]==b[:b.index('-o')]
rows=base+extra
lookup={(int(r['n']),r['implementation']):r for r in rows}
assert len(lookup)==len(rows), 'duplicate size/implementation'
sizes=sorted({n for n,v in lookup})
fields=['n','implementation','median_ms','gflops','min_ms','max_ms','max_abs_error','source']
with (run/'combined.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
    for n in sizes:
        for v in versions:
            if (n,v) not in lookup: continue
            r=lookup[n,v]
            row={key:r[key] for key in fields if key!='source'}
            row['source']='baseline/summary.csv' if r in base else folder.name+'/summary.csv'
            writer.writerow(row)

figures=folder/'figures'; figures.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':180})
colors=['#a9a9a9','#8b74a7','#4488c2','#54677c','#14866d']
labels=['Naive','Loop order','NEON','Register 4 x 8','Cache 64 x 128 x 128']
fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
for v,label,color in zip(versions,labels,colors):
    if not any((n,v) in lookup for n in sizes): continue
    values=[float(lookup[n,v]['gflops']) if (n,v) in lookup else np.nan for n in sizes]
    axes[0].plot(sizes,values,'o-',label=label,color=color,markersize=4)
ratios=[float(lookup[n,'register_4x8']['median_ms'])/float(lookup[n,'cache_4x8']['median_ms']) for n in sizes]
axes[1].plot(sizes,ratios,'o-',color=colors[-1],markersize=4)
axes[1].axhline(1,color='#888',linestyle='--',linewidth=1)
axes[0].set(xlabel='Square matrix size N',ylabel='GFLOP/s',title='Five versions; same fixed kernels',ylim=(0,None))
handles,legend_labels=axes[0].get_legend_handles_labels()
fig.legend(handles,legend_labels,fontsize=8,loc='outside lower center',ncol=5)
axes[1].set(xlabel='Square matrix size N',ylabel='Register time / cache time',title='Cache blocking: above 1 is faster')
for ax in axes: ax.grid(alpha=.2)
fig.suptitle('Apple M4 / 1 thread / 7-sample medians / no tile search\n'
             'N > 2048: only register/cache measured; missing values are not extrapolated.',fontsize=11)
for ext in ['png','svg','pdf']:
    fig.savefig(figures/f'comparison.{ext}',bbox_inches='tight')
plt.close(fig)

lines=['# 行列積ベンチマーク再実行','',
       '5版比較と、大きいサイズでのキャッシュブロッキングの効果を同じ表・図にまとめました。',
       '**今回はタイル探索を行わず、既定のMC=64、NC=128、KC=128を全サイズで固定しています。**',
       'レジスタ版とキャッシュ版は5版比較と同じ実装です。追加用CLIは対象版の選択だけを変更し、カーネルのソースとコンパイル条件が一致することを確認しています。','',
       '両版は同じ4×8マイクロカーネルのCソースを共有しますが、インライン展開後の命令選択なども性能差に含まれます。この結果はコンパイルされた実装全体の比較です。','',
       '時間は7サンプルの中央値（ms）。速度比はレジスタ版時間÷キャッシュ版時間です。',
       ('32〜2048は5版、大行列の2304・2560・3072は効果の確認に必要な2版を追加測定しています。' if base else '全サイズでレジスタ版とキャッシュ版の2版を測定しています。')+'`—` は未計測で、推定値ではありません。','',
       '| N | naive | loop_order | NEON | レジスタ4×8 | キャッシュ4×8 | cacheの対register速度比 |',
       '|---:|---:|---:|---:|---:|---:|---:|']
for n,ratio in zip(sizes,ratios):
    cells=[f"{float(lookup[n,v]['median_ms']):.4f}" if (n,v) in lookup else '—' for v in versions]
    lines.append(f'| {n} | '+' | '.join(cells)+f' | {ratio:.3f}× |')
relative=folder.relative_to(run).as_posix()
lines+=['',f'![5版の性能とキャッシュブロッキングの効果]({relative}/figures/comparison.png)','',
        '## 条件と検証','',
        '- C、Apple Clang、Arm NEON、単精度float、row-major、単一スレッド。',
        '- 全版共通の-O3 / apple-m4 / FMA有効。自動ベクトル化とLTOは無効。',
        '- 同じサイズの比較では同じA/B/Cバッファを使用。確保・入力生成・参照計算・検証は計時外。',
        '- 計時直前に対象版を1回ウォームアップし、各ラウンドの実行順をシャッフル。全7サンプルを採用。',
        '- 小行列は10ms以上のバッチで計測。必要なC初期化は各関数内で実行し、計時に含める。',
        '- 各サイズ・各サンプル後に全出力要素を独立した倍精度参照と比較。',
        '- 新しいCLI選択モードも8・17の小サイズで出力版数・名前と正しさを確認済み。','']
max_error=max(float(r['max_abs_error']) for r in rows)
lines += [f'集計{len(rows)}行・生データ{len(base_raw)+len(extra_raw)}サンプルの実行順・中央値・最小最大値を照合しました。全測定が誤差検証を通過し、最大絶対誤差は{max_error:.3g}でした。','',
          '## 結果の読み方','']
for n in [1024,2048,2304,2560,3072]:
    if n in sizes:
        ratio=ratios[sizes.index(n)]
        lines.append(f'- N={n}: キャッシュ版はレジスタ版の{ratio:.3f}倍の速度。')
lines+=['',
        '数値はこの実行の結果です。Pコアへの固定や周波数制御はしておらず、温度・OSのスケジューリング・他の処理の影響は残ります。最小最大時間はCSVに保存しています。',
        '時間の差をそのままキャッシュミス回数の差と解釈することはできません。以前のカウンタ診断や探索の記録は過去の実験として分離しています。','',
        '## 生データと記録','',
        '- [統合した集計CSV](combined.csv)',
        *(['- [5版の生データ](baseline/raw.csv) / [5版の集計](baseline/summary.csv) / [5版のレポート](baseline/report.md)'] if base else []),
        f'- [追加測定の生データ]({relative}/raw.csv) / [追加測定の集計]({relative}/summary.csv)',
        *(['- [実行メタデータ](metadata.json) / [実機・キャッシュ容量](hardware.txt) / [環境](environment.json)'] if (run/'metadata.json').exists() else []),
        f'- [追加測定のコマンドとソースのハッシュ]({relative}/metadata.json)',
        *(['- [通常検証・ASan／UBSanのログ](validation.log)'] if (run/'validation.log').exists() else []),'']
(run/'report.md').write_text('\n'.join(lines))
(folder/'report.md').write_text('# 固定タイルによる追加測定\n\n[5版比較と統合したレポート](../report.md)を参照してください。\n\n'
    'MC=64、NC=128、KC=128を固定し、タイル探索は行っていません。\n\n[raw.csv](raw.csv) / [summary.csv](summary.csv) / [metadata.json](metadata.json)\n')
print('PASS:',len(rows),'summary rows;',len(base_raw)+len(extra_raw),'samples; fixed tile',meta['tile'])
print('\n'.join(lines[:25]))
