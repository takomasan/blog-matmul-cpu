"""Extend the five-version benchmark with the same fixed register/cache kernels."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--prepare-only',action='store_true')
args=parser.parse_args()
out=args.out.resolve()
out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()): raise SystemExit(f'{out} must be empty')
baseline=out.parent/'baseline'
has_baseline=(baseline/'summary.csv').exists()
sizes=[2304,2560,3072] if has_baseline else [32,64,128,256,512,1024,1536,2048,2304,2560,3072]
metadata={'kind':'fixed_blocking','started_at':datetime.now().astimezone().isoformat(),
          'sizes':sizes,'tile':[64,128,128],'register_tile':[4,8],'repeats':7,
          'implementations':['register_4x8','cache_4x8'],
          'selection_rule':'no search; retain the five-version benchmark default cache tile',
          'compiler_flags':'-std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wpedantic -ffp-contract=fast -fno-vectorize -fno-slp-vectorize',
          'source_sha256':{}}
source=out/'source';source.mkdir()
for path in [*sorted((root/'src').glob('*.[ch]')),root/'Makefile',root/'experiments.py',Path(__file__).resolve()]:
    relative=path.relative_to(root)
    target=source/relative;target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,target)
    metadata['source_sha256'][str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
(out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
if args.prepare_only:
    print('Prepared fixed blocking comparison:',out)
    raise SystemExit(0)
with (out/'build.log').open('w') as log:
    subprocess.run(['make','build/bench-extended'],cwd=root,stdout=log,stderr=log,check=True)
binary=root/'build/bench-extended'
metadata['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest()
# Test the new selector before running expensive sizes; kernels are unchanged.
with (out/'selector-test-summary.csv').open('w') as summary, (out/'selector-test.log').open('w') as log:
    subprocess.run([str(binary),'--blocking-only',str(out/'selector-test-raw.csv'),'8','17'],
                   cwd=root,stdout=summary,stderr=log,check=True)
test=list(csv.DictReader((out/'selector-test-summary.csv').open()))
assert len(test)==4 and {r['implementation'] for r in test}==set(metadata['implementations'])
command=[str(binary),'--blocking-only',str(out/'raw.csv'),*map(str,sizes)]
metadata['command']=command
(out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('Fixed cache tile:',metadata['tile'],'sizes:',sizes,flush=True)
with (out/'summary.csv').open('w') as summary, (out/'run.log').open('w') as log:
    subprocess.run(command,cwd=root,stdout=summary,stderr=log,check=True)
metadata['completed_at']=datetime.now().astimezone().isoformat()
(out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('Complete:',out,flush=True)
