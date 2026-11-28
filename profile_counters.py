"""Record CPU Counters separately from timings; export the data and signpost interval.

Run after experiments.py completes. xctrace requires permission to profile processes.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--study',type=Path,required=True)
parser.add_argument('--sizes',type=int,nargs='+',default=[128,1024,2048,3072])
parser.add_argument('--seconds',type=int,default=6)
parser.add_argument('--mode',choices=['processing','l1d_miss_sampling','bottlenecks'],default='processing')
args=parser.parse_args()
study=args.study.resolve()
assert 'completed_at' in json.loads((study/'metadata.json').read_text()), 'finish timings first'
selected=json.loads((study/'selection.json').read_text())['selected']
out=study/'counters'
out.mkdir(exist_ok=True)
(out/'profile-source-sha256.json').write_text(json.dumps({str(p.relative_to(root)):
    hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'src/matmul.c',
        root/'src/experiments.c',root/'src/bench_common.h',root/'build/experiments-profile']},indent=2)+'\n')
options=json.loads((root/'config/cpu-counters.json').read_text())
options['CPU Counters']['selectedCountingMode']['countingMode']=args.mode
options['CPU Counters']['selectedCountingModeDisplayName']={
    'processing':'Instruction Processing','l1d_miss_sampling':'L1D Cache Miss Sampling',
    'bottlenecks':'CPU Bottlenecks'}[args.mode]
option_path=out/f'{args.mode}-options.json'
option_path.write_text(json.dumps(options,indent=2)+'\n')
cases=[(n,name,tile) for n in args.sizes
       for name,tile in [('register',[0,0,0]),('cache_selected',selected)]]
for n,name,tile in cases:
    prefix=out/f'{args.mode}-{n}-{name}'
    completed=Path(str(prefix)+'-completed.json')
    if completed.exists():
        print('Already complete:',prefix,flush=True); continue
    trace=Path(str(prefix)+'.trace')
    if trace.exists():
        raise SystemExit(f'partial trace exists: {trace}; inspect or choose another study')
    stdout=Path(str(prefix)+'-target.csv')
    command=['xcrun','xctrace','record','--template','CPU Counters',
             '--recording-options',str(option_path),'--no-prompt',
             '--output',str(trace),'--target-stdout',str(stdout),
             '--launch','--',str(root/'build/experiments-profile'),'--profile',
             str(n),*map(str,tile),str(args.seconds)]
    print('Recording:',prefix,flush=True)
    started=datetime.now().astimezone().isoformat()
    with Path(str(prefix)+'-record.log').open('w') as log:
        subprocess.run(command,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=log,check=True)
    toc=Path(str(prefix)+'-toc.xml')
    subprocess.run(['xcrun','xctrace','export','--input',str(trace),'--toc','--output',str(toc)],check=True)
    # These two tables contain the marked interval, per-thread cycle counts,
    # metric fractions, and core type; the full trace retains other tables.
    for schema in ['OSSignpostIntervals','MetricTableForThread']:
        xpath=f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
        subprocess.run(['xcrun','xctrace','export','--input',str(trace),'--xpath',xpath,
                        '--output',str(prefix)+f'-{schema}.xml'],check=True)
    completed.write_text(json.dumps({'started_at':started,
        'completed_at':datetime.now().astimezone().isoformat(),'command':command,
        'n':n,'configuration':name,'tile':tile,'mode':args.mode},indent=2)+'\n')
print('Complete:',out,flush=True)
