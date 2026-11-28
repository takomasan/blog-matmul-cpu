"""Summarize hardware metrics only inside the matmul_profile signpost.

MetricTableForThread provides named fractions and cycle counts. The UI's
CounterMetricByThread uint64-array is NOT a raw hardware-counter array.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--study',type=Path,required=True)
args=parser.parse_args()
folder=args.study.resolve()/'counters'
selected=json.loads((args.study.resolve()/'selection.json').read_text())['selected']
selected_label='固定'+'×'.join(map(str,selected))

class Table:
    def __init__(self,path):
        self.root=ET.parse(path).getroot()
        self.refs={e.get('id'):e for e in self.root.iter() if e.get('id')}
        self.columns=[c.findtext('mnemonic') for c in self.root.findall('.//schema/col')]
    def resolve(self,e):
        while e.get('ref'): e=self.refs[e.get('ref')]
        return e
    def rows(self):
        for row in self.root.iter('row'):
            assert len(row)==len(self.columns)
            yield dict(zip(self.columns,[self.resolve(c) for c in row]))
    def tid(self,e):
        return int(self.resolve(e.find('tid')).text)

metrics=['executing','execution_latency','memory_miss','memory_miss_executing','non_critical_memory_miss']
output=[]
for completed in sorted(folder.glob('processing-*-completed.json')):
    meta=json.loads(completed.read_text())
    prefix=str(completed)[:-len('-completed.json')]
    marker=Table(prefix+'-OSSignpostIntervals.xml')
    intervals=[r for r in marker.rows() if r['name'].text=='matmul_profile']
    assert len(intervals)==1
    interval=intervals[0]
    start=int(interval['start'].text); end=start+int(interval['duration'].text)
    thread=marker.tid(interval['start-thread'])
    calls=int(re.search(r'calls=([\d,]+)',interval['end-message'].get('fmt')).group(1).replace(',',''))
    target=list(csv.DictReader(open(prefix+'-target.csv')))
    assert len(target)==1 and int(target[0]['calls'])==calls
    assert abs(float(target[0]['elapsed_seconds'])-(end-start)/1e9)<.02
    table=Table(prefix+'-MetricTableForThread.xml')
    groups={}
    for r in table.rows():
        if table.tid(r['thread'])!=thread: continue
        t=int(r['timestamp'].text); d=int(r['duration'].text)
        if t>=end or t+d<=start: continue
        key=(t,d,r['core'].text)
        name=r['metric-name'].text
        group=groups.setdefault(key,{})
        assert name not in group
        group[name]=int(r['sum'].text) if name=='cycle' and r['sum'].text else (
            float(r['average'].text) if r['average'].text else 0.0)
    cycle_total=0.; pcycles=0.; contributions={name:0. for name in metrics}
    covered=0.; buckets=0; edge_ns=0
    for (t,d,core),group in groups.items():
        if not d: continue
        overlap=min(end,t+d)-max(start,t)
        if overlap<=0: continue
        assert 'cycle' in group and all(name in group for name in metrics)
        # At most two boundary buckets are prorated by time. This is an
        # approximation: counters need not accrue uniformly within a bucket.
        weight=overlap/d
        cycles=group['cycle']*weight
        cycle_total+=cycles
        pcycles+=cycles if core=='Performance' else 0
        for name in metrics:
            assert 0<=group[name]<=1.00001
            contributions[name]+=cycles*group[name]
        covered+=overlap; buckets+=1
        if overlap!=d: edge_ns+=overlap
    assert cycle_total>0 and buckets>0
    # Named component fractions should account for approximately all cycles.
    assert .98<sum(contributions.values())/cycle_total<1.02
    n=meta['n']; flops=2*n**3
    record={'n':n,'configuration':meta['configuration'],'calls':calls,
            'checksum':float(target[0]['checksum']),
            'interval_seconds':(end-start)/1e9,'cycles_per_call':cycle_total/calls,
            'cycles_per_flop':cycle_total/calls/flops,
            'critical_miss_cycles_per_call':contributions['memory_miss']/calls,
            'critical_while_executing_cycles_per_call':contributions['memory_miss_executing']/calls,
            'combined_critical_cycles_per_flop':(contributions['memory_miss']+contributions['memory_miss_executing'])/calls/flops,
            'pcore_cycle_percent':100*pcycles/cycle_total,'buckets':buckets,
            'boundary_overlap_seconds':edge_ns/1e9,'counter_covered_seconds':covered/1e9}
    record.update({name+'_percent':100*contributions[name]/cycle_total for name in metrics})
    output.append(record)
assert len(output)==8 and {r['n'] for r in output}=={128,1024,2048,3072}, 'need all four sizes x two configurations'
for n in {r['n'] for r in output}:
    assert len({r['checksum'] for r in output if r['n']==n})==1, 'profile checksums differ'
output.sort(key=lambda r:(r['n'],r['configuration']!='register'))
with (folder/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
lines=['## CPU Countersによる確認','',
       '時間測定とは別に、Instruments 27.2のCPU Counters / Instruction Processingを記録しました。',
       '初期化・ウォームアップの後に付けた `matmul_profile` signpost区間と、そのメインスレッドだけを集計しています。',
       '指定時間を超えるまで計算を繰り返し、長い1回は最後まで実行します。各ケースの区間時間と計算回数はCSVに保存しています。',
       '各ケース1回のプロファイルであり、主計測の7サンプル中央値とは別の診断値です。','',
       '| N | 構成 | cycles/FLOP | Critical L1D miss | While executing | Pコア由来cycle |',
       '|---:|---|---:|---:|---:|---:|']
for r in output:
    label='レジスタ版相当' if r['configuration']=='register' else selected_label
    lines.append(f"| {r['n']} | {label} | {r['cycles_per_flop']:.4f} | {r['memory_miss_percent']:.2f}% | {r['memory_miss_executing_percent']:.2f}% | {r['pcore_cycle_percent']:.1f}% |")
lookup={(r['n'],r['configuration']):r for r in output}
a,b=lookup[2048,'register'],lookup[2048,'cache_selected']
c,d=lookup[3072,'register'],lookup[3072,'cache_selected']
lines+=['',
        f"Critical L1D missは、2048で {a['memory_miss_percent']:.2f}% → {b['memory_miss_percent']:.2f}%、3072で {c['memory_miss_percent']:.2f}% → {d['memory_miss_percent']:.2f}% となりました。",
        f"3072のcycles/FLOPは {c['cycles_per_flop']:.4f} → {d['cycles_per_flop']:.4f} です。",
        '128・1024も併記し、小行列での時間測定と比較できるようにしています。','',
        '![計算区間のCPUカウンタ比較](../figures/cpu-counters.png)','',
        '`Critical L1D miss` は、命令ウィンドウにµopがあるのに実行できず、最も古い追跡対象のload/storeがL1Dミスを起こしているサイクルの割合です。',
        '`While executing` は、そのミスがある一方で他のµopを実行しているサイクルの割合です。これらは**キャッシュミス率やミス回数ではありません**。',
        'L2ミスの個別回数、命令数、IPCは今回のモードからは集計していません。L1DミスがL2でヒットしたか、さらに下位へ進んだかも、この表だけでは区別できません。','',
        'Instrumentsが出力する名前付き指標の割合を、同じ区間のCPUサイクル数で加重平均しています。周期数÷計算回数÷(2N³)をcycles/FLOPとしています。',
        'signpostの境界をまたぐ測定バケットだけは時間比で按分するため、サイクル値は近似です。P/Eコアへの固定や周波数制御はしていません。',
        '計算回数・区間時間・境界バケットの長さ・生のサイクル値と指標は、このディレクトリのCSV・XML・traceにあります。',
        'Instrumentsの説明は [Apple公式](https://developer.apple.com/videos/play/wwdc2025/308/) も参照してください。','']
(folder/'report.md').write_text('\n'.join(lines))
print('\n'.join(lines))
