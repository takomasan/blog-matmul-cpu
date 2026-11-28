"""Rebuild, verify, and rerun both benchmark suites into a fresh run directory."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'experiments/runs'/datetime.now().strftime('%Y%m%d-%H%M%S'))
args=parser.parse_args()
out=args.out.resolve()
out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()):
    raise SystemExit(f'{out} must be empty')
metadata={'started_at':datetime.now().astimezone().isoformat(),'status':'running',
          'baseline_sizes':[32,64,128,256,512,1024,1536,2048],
          'samples':7,'threads':1,'platform':platform.platform(),'stages':[]}
source=out/'source'
paths=[*sorted((root/'src').glob('*.[ch]')),*sorted(root.glob('*.py')),
       root/'Makefile',root/'README.md',root/'config/cpu-counters.json']
metadata['source_sha256']={}
for path in paths:
    relative=path.relative_to(root)
    target=source/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,target)
    metadata['source_sha256'][str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()

def save():
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')

def index():
    lines=['# 実験記録','',
           '実測結果・考察・生データ・図・環境情報は、実行ごとのディレクトリに保存します。',
           '測定条件と実行手順は [プロジェクトREADME](../README.md) を参照してください。','',
           '## 実行一覧','']
    for path in sorted((root/'experiments/runs').glob('*/metadata.json'),reverse=True):
        state=json.loads(path.read_text())
        relative=path.parent.relative_to(root/'experiments')
        lines.append(f"- [{path.parent.name}]({relative.as_posix()}/report.md): {state['status']}（{state['started_at']}）")
    archived_report=root/'experiments/archive/20261122-before-rerun/report.md'
    if archived_report.is_file():
        lines+=['','## 過去の記録','',
                '- [READMEから移した再計測前の記録](archive/20261122-before-rerun/report.md)']
    lines.append('')
    (root/'experiments/README.md').write_text('\n'.join(lines))

def stage(name,command,stdout_path=None):
    entry={'name':name,'command':command,'started_at':datetime.now().astimezone().isoformat()}
    metadata['stages'].append(entry); save()
    print('Running:',name,flush=True)
    with (out/f'{name}.log').open('w') as log:
        if stdout_path:
            with stdout_path.open('w') as stdout:
                result=subprocess.run(command,cwd=root,stdout=stdout,stderr=log)
        else:
            result=subprocess.run(command,cwd=root,stdout=log,stderr=log)
    entry['completed_at']=datetime.now().astimezone().isoformat()
    entry['returncode']=result.returncode; save()
    result.check_returncode()

(out/'report.md').write_text('# ベンチマーク再実行\n\n計測中です。進捗と実行条件は [metadata.json](metadata.json)、各段階のログに保存しています。\n')
(root/'experiments').mkdir(exist_ok=True)
(root/'experiments/latest-run.txt').write_text(str(out.relative_to(root))+'\n')
save(); index()
print('Output:',out,flush=True)
try:
    environment=[]
    for command in [['clang','--version'],['sw_vers'],['uname','-a'],['pmset','-g','batt']]:
        result=subprocess.run(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        environment.append({'command':command,'returncode':result.returncode,'output':result.stdout})
    (out/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    stage('validation',['make','test','sanitize','experiment-test','experiment-sanitize','assembly','build/experiments-profile'])
    metadata['binary_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [root/'build/bench',root/'build/experiments',root/'build/experiments-profile']}
    save()
    baseline=out/'baseline'; baseline.mkdir()
    stage('baseline',[str(root/'build/bench'),str(baseline/'raw.csv'),*map(str,metadata['baseline_sizes'])],baseline/'summary.csv')
    stage('cache-study',['python3',str(root/'experiments.py'),'--out',str(out/'cache-study')])
    stage('baseline-report',['python3',str(root/'report.py'),'--input',str(baseline)])
    metadata['status']='complete'
    metadata['completed_at']=datetime.now().astimezone().isoformat()
    (out/'report.md').write_text('# ベンチマーク再実行\n\n'
        f"開始: {metadata['started_at']}。終了: {metadata['completed_at']}。\n\n"
        '- [5版比較](baseline/report.md)\n'
        '- [固定タイルでの大行列の追加測定](cache-study/report.md)\n'
        '- [実行条件・ソースと実行ファイルのハッシュ](metadata.json)\n'
        '- [環境](environment.json)\n\n'
        '各測定は単一スレッド、共通コンパイル条件、計時直前のウォームアップ、順序シャッフル、7サンプルの中央値です。\n'
        'MC=64、NC=128、KC=128を全サイズで固定し、タイル探索は行いません。\n')
except BaseException as error:
    metadata['status']='failed'; metadata['error']=str(error)
    metadata['stopped_at']=datetime.now().astimezone().isoformat()
    raise
finally:
    save(); index()
print('Complete:',out,flush=True)
