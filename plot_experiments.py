"""Audit CSVs and write figures and a report inside the experiment directory."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--input', type=Path, required=True)
args = parser.parse_args()
folder = args.input.resolve()
if json.loads((folder/'metadata.json').read_text()).get('kind')=='fixed_blocking':
    subprocess.run([sys.executable,str(root/'plot_blocking.py'),'--input',str(folder)],check=True)
    raise SystemExit(0)

def load(phase):
    rows = list(csv.DictReader((folder/f'{phase}-summary.csv').open()))
    raw = list(csv.DictReader((folder/f'{phase}-raw.csv').open()))
    keys = {(int(r['n']),r['configuration']) for r in rows}
    assert len(keys)==len(rows) and len(raw)==7*len(rows)
    for n,name in keys:
        samples = [r for r in raw if int(r['n'])==n and r['configuration']==name]
        assert {int(r['sample']) for r in samples}==set(range(1,8))
        assert all(r['bitwise_match']=='1' and float(r['seconds_per_call'])>0 for r in samples)
        summary = next(r for r in rows if int(r['n'])==n and r['configuration']==name)
        assert summary['bitwise_match']=='1'
        times = [float(r['seconds_per_call'])*1000 for r in samples]
        assert math.isclose(statistics.median(times),float(summary['median_ms']),rel_tol=1e-8)
        assert math.isclose(min(times),float(summary['min_ms']),rel_tol=1e-8)
        assert math.isclose(max(times),float(summary['max_ms']),rel_tol=1e-8)
    for n in {int(r['n']) for r in rows}:
        configurations = {r['configuration'] for r in rows if int(r['n'])==n}
        for sample in range(1,8):
            group=[r for r in raw if int(r['n'])==n and int(r['sample'])==sample]
            assert {r['configuration'] for r in group}==configurations
            assert sorted(int(r['position']) for r in group)==list(range(1,len(configurations)+1))
    return rows,raw

grid,gridraw=load('grid')
scan,scanraw=load('scan')
validation,validationraw=load('validation')
metadata=json.loads((folder/'metadata.json').read_text())
assert 'completed_at' in metadata
for path,digest in metadata['sha256'].items():
    if not path.startswith('build/'):
        assert hashlib.sha256((folder/'source'/Path(path).name).read_bytes()).hexdigest()==digest, path
selection=json.loads((folder/'selection.json').read_text())
selected=tuple(selection['selected'])
ranked=sorted((r for r in grid if r['configuration']!='register'),
              key=lambda r:(float(r['median_ms']),*(int(r[x]) for x in ['mc','nc','kc'])))
assert len(ranked)==27
assert [tuple(int(r[x]) for x in ['mc','nc','kc']) for r in ranked[:3]]==[tuple(t) for t in selection['top_three']]
assert metadata['started_at']<selection['selected_before_validation']<metadata['completed_at']
rows=scan+validation
raw=scanraw+validationraw
sizes=sorted({int(r['n']) for r in rows})
lookup={(int(r['n']),r['configuration']):r for r in rows}
assert len(lookup)==len(rows)
assert sizes==sorted(metadata['scan_sizes']+metadata['validation_sizes'])
figures=folder/'figures'
figures.mkdir(exist_ok=True)
figure_links='figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':180})

def save(fig,name):
    for ext in ['png','svg','pdf']:
        fig.savefig(figures/f'{name}.{ext}',bbox_inches='tight')
    plt.close(fig)

colors={'register':'#54677c','cache_default':'#dd8430','cache_selected':'#14866d'}
labels={'register':'Register (unblocked)', 'cache_default':'Cache 64 x 128 x 128',
        'cache_selected':'Cache '+' x '.join(map(str,selected))+' (selected at 2048)'}
fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
for name in colors:
    gf=[float(lookup[n,name]['gflops']) for n in sizes]
    axes[0].plot(sizes,gf,'o-',label=labels[name],color=colors[name],markersize=4)
    if name!='register':
        ratios=[float(lookup[n,'register']['median_ms'])/float(lookup[n,name]['median_ms']) for n in sizes]
        axes[1].plot(sizes,ratios,'o-',label=labels[name],color=colors[name],markersize=4)
axes[0].set(xlabel='Square matrix size N',ylabel='GFLOP/s',title='Same 4 x 8 kernel; fixed cache tiles')
axes[0].set_ylim(bottom=0)
axes[0].legend(fontsize=8,loc='lower left')
axes[1].axhline(1,color='#888888',linestyle='--',linewidth=1)
axes[1].set(xlabel='Square matrix size N',ylabel='Register time / cache time',title='Above 1: cache blocking is faster')
for ax in axes:
    ax.grid(alpha=.2)
fig.suptitle('Apple M4 / 1 thread / 7-sample medians / runtime tile sizes',fontsize=12)
save(fig,'size-scan')

# A close-up keeps neighboring non-power-of-two sizes distinct.
near=[n for n in sizes if 1536<=n<=2304]
fig,ax=plt.subplots(figsize=(8.8,4),layout='constrained')
x=np.arange(len(near)); width=.24
for i,name in enumerate(colors):
    values=[float(lookup[n,name]['median_ms']) for n in near]
    ax.bar(x+(i-1)*width,values,width,color=colors[name],label=labels[name])
ax.set(xticks=x,xticklabels=near,xlabel='Square matrix size N (categorical spacing)',
       ylabel='Median time (ms)',title='Neighbors of N=2048; all sizes are multiples of 8')
ax.legend(fontsize=8)
ax.grid(axis='y',alpha=.2)
save(fig,'size-neighbors')

fig,axes=plt.subplots(1,3,figsize=(10,3.9),layout='constrained')
values=[float(r['gflops']) for r in ranked]
for ax,kc in zip(axes,[64,128,256]):
    data=np.array([[float(next(r for r in ranked if
        (int(r['mc']),int(r['nc']),int(r['kc']))==(m,n,kc))['gflops'])
        for n in [64,128,256]] for m in [32,64,128]])
    image=ax.imshow(data,origin='lower',cmap='YlGnBu',vmin=min(values),vmax=max(values))
    ax.set(xticks=range(3),xticklabels=[64,128,256],yticks=range(3),yticklabels=[32,64,128],
           xlabel='NC',ylabel='MC',title=f'KC = {kc}')
    for i in range(3):
        for j in range(3):
            value=data[i,j]
            ax.text(j,i,f'{value:.1f}',ha='center',va='center',
                    color='white' if value>(min(values)+max(values))/2 else '#182736')
    if selected[2]==kc:
        ax.add_patch(plt.Rectangle(([64,128,256].index(selected[1])-.46,
                                   [32,64,128].index(selected[0])-.46),.92,.92,
                                  fill=False,edgecolor='#e23645',linewidth=2.5))
fig.colorbar(image,ax=axes,shrink=.8,label='GFLOP/s (median)')
fig.suptitle('27 cache tiles at N=2048; red border = frozen selection',fontsize=12)
save(fig,'tile-grid')

ablations=['register','mn_default','cache_default']
if 'mn_selected' in {r['configuration'] for r in validation}:
    ablations+=['mn_selected']
ablations+=['cache_selected']
acolors={'register':'#54677c','mn_default':'#ba9c62','cache_default':'#dd8430',
         'mn_selected':'#75ad9e','cache_selected':'#14866d'}
alabels={'register':'Unblocked','mn_default':'MN 64 x 128', 'cache_default':'MNK 64 x 128 x 128',
         'mn_selected':f'MN {selected[0]} x {selected[1]}',
         'cache_selected':'MNK '+' x '.join(map(str,selected))}
vs=metadata['validation_sizes']
fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
for ax,n in zip(axes.flat,vs):
    values=[float(lookup[n,'register']['median_ms'])/float(lookup[n,c]['median_ms']) for c in ablations]
    ax.barh(range(len(ablations)),values,color=[acolors[c] for c in ablations])
    ax.set(yticks=range(len(ablations)),yticklabels=[alabels[c] for c in ablations],
           xlabel='Speedup vs unblocked',title=f'N = {n}')
    ax.invert_yaxis(); ax.axvline(1,color='#999',linewidth=1,linestyle='--')
    for i,v in enumerate(values): ax.text(v+.02,i,f'{v:.2f}x',va='center',fontsize=8)
    ax.set_xlim(0,max(values)*1.22)
fig.suptitle('MN tiling vs MNK tiling; KC=K for MN-only',fontsize=12)
save(fig,'ablation')

lines=['## キャッシュブロッキングの追加実験','',
       '同じ4×8のマイクロカーネルを使い、実行時タイル指定の単一関数で比較しました。',
       'レジスタ版相当は MC=M、NC=N、KC=K とし、キャッシュ版は指定寸法で分割しています。',
       '5版比較とはコンパイルされた経路と入力seedが異なるため、絶対時間を混ぜて比較していません。','',
       '2048で27通りを測り、中央値が最小の **MC=%d、NC=%d、KC=%d** を選びました。'%selected,
       'この寸法を固定して別サイズを測定しました。各サイズごとに最速候補を選び直してはいません。',
       '2048の探索に使ったデータと、固定寸法での2048の再測定は別の測定です。','',
       '時間は7サンプルの中央値（ms）。速度比はレジスタ版時間÷キャッシュ版時間です。','',
       '| N | レジスタ版相当 | 既定64×128×128 | 選択した固定寸法 | 既定の速度比 | 選択寸法の速度比 |',
       '|---:|---:|---:|---:|---:|---:|']
for n in sizes:
    a,b,c=[float(lookup[n,name]['median_ms']) for name in colors]
    lines.append(f'| {n} | {a:.4f} | {b:.4f} | {c:.4f} | {a/b:.3f}× | {a/c:.3f}× |')
lines+=['',f'![サイズ別の性能と速度比]({figure_links}/size-scan.png)',
        '',f'![2048近傍の時間比較]({figure_links}/size-neighbors.png)',
        '',f'![27候補のヒートマップ]({figure_links}/tile-grid.png)',
        '',f'![分割方法の比較]({figure_links}/ablation.png)','',
        '探索上位3候補を、探索に使わなかったサイズでも比較しました。時間は中央値（ms）です。','',
        '| MC×NC×KC | 2048・探索 | '+' | '.join(map(str,vs))+' |',
        '|---|---:|'+'---:|'*len(vs)]
for idx,tile in enumerate(selection['top_three']):
    label=['cache_selected','runner_up_2','runner_up_3'][idx]
    values=[float(lookup[n,label]['median_ms']) for n in vs]
    lines.append('| '+'×'.join(map(str,tile))+f" | {float(ranked[idx]['median_ms']):.3f} | "+
                 ' | '.join(f'{v:.3f}' for v in values)+' |')
max_error=max(float(r['max_abs_error']) for r in grid+rows)
max_spread=max(((float(r['max_ms'])/float(r['min_ms']),r) for r in grid+rows),key=lambda pair:pair[0])
lines+=['',f'全候補・全サイズ・全測定サンプルが倍精度参照の誤差検証を通過し、元のレジスタ版とビット単位でも一致しました。最大絶対誤差は {max_error:.3g} でした。',
        f"最大のサンプル最大値÷最小値は {max_spread[0]:.2f} 倍（N={max_spread[1]['n']}、{max_spread[1]['configuration']}）でした。",
        '全サンプルを採用しています。生データと集計CSVに最小・最大時間も残しています。','']
(folder/'report.md').write_text('\n'.join(lines))
print('CSV audit passed:',len(grid+rows),'summary rows,',len(gridraw+raw),'samples; selection',selected)
print('\n'.join(lines[:26]))

counter_file=folder/'counters/summary.csv'
if counter_file.exists():
    counters=list(csv.DictReader(counter_file.open()))
    counter_sizes=[128,1024,2048,3072]
    clookup={(int(r['n']),r['configuration']):r for r in counters}
    assert len(clookup)==8
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    x=np.arange(4); width=.35
    for i,name in enumerate(['register','cache_selected']):
        a=[float(clookup[n,name]['cycles_per_flop']) for n in counter_sizes]
        b=[float(clookup[n,name]['memory_miss_percent']) for n in counter_sizes]
        axes[0].bar(x+(i-.5)*width,a,width,label=labels[name],color=colors[name])
        bars=axes[1].bar(x+(i-.5)*width,b,width,color=colors[name])
        axes[1].bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
    for ax in axes:
        ax.set(xticks=x,xticklabels=counter_sizes,xlabel='Square matrix size N')
        ax.grid(axis='y',alpha=.2)
    axes[0].set(ylabel='Cycles / FLOP',title='Cycles per unit of work')
    axes[0].legend(fontsize=8)
    axes[1].set(ylabel='Fraction of cycles (%)',title='Critical L1D cache miss (no uop executes)',ylim=(0,65))
    fig.suptitle('CPU Counters / Instruction Processing / marked kernel region',fontsize=12)
    fig.text(.5,-.025,'One profile per case. Cycle fractions are not cache miss rates.',ha='center',fontsize=9)
    save(fig,'cpu-counters')
