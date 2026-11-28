"""Run the preregistered coarse search, select once, then validate on other sizes."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
from datetime import datetime

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--search',action='store_true',help='explicitly run the 27-tile search')
parser.add_argument('--prepare-only', action='store_true', help='write the plan and source snapshot without measuring')
args = parser.parse_args()
if not args.search:
    command=['python3',str(root/'compare_blocking.py'),'--out',str(args.out)]
    if args.prepare_only: command.append('--prepare-only')
    subprocess.run(command,check=True)
    raise SystemExit(0)
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()):
    raise SystemExit(f'{out} must be empty; use --out for another run')
binary = root / 'build/experiments'
metadata = {
    'started_at': datetime.now().astimezone().isoformat(),
    'selection_size': 2048,
    'grid_mc': [32, 64, 128], 'grid_nc': [64, 128, 256], 'grid_kc': [64, 128, 256],
    'scan_sizes': [32, 128, 1792, 2040, 2048, 2304, 2560],
    'validation_sizes': [1024, 1536, 2056, 3072],
    'selection_rule': 'three lowest medians at N=2048, ties broken by (mc,nc,kc); freeze winner before validation',
    'repeats': 7, 'warmup_before_each_sample': True,
    'compiler_flags': '-std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wpedantic -ffp-contract=fast -fno-vectorize -fno-slp-vectorize -g',
    'sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [root/'src/matmul.c', root/'src/matmul.h', root/'src/experiments.c',
                         root/'src/bench_common.h', root/'Makefile', Path(__file__).resolve(), binary]},
}
(out/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
snapshot=out/'source'
snapshot.mkdir()
for path in metadata['sha256']:
    if not path.startswith('build/'):
        (snapshot/Path(path).name).write_bytes((root/path).read_bytes())
if args.prepare_only:
    print('Prepared (no measurements):',out)
    raise SystemExit(0)

def run(name, configs, sizes):
    path = out / f'{name}-configs.txt'
    path.write_text('# name mc nc kc; zero means entire dimension\n'+
                    ''.join(f'{label} {m} {n} {k}\n' for label, m, n, k in configs))
    command = [str(binary), '--run', str(out/f'{name}-raw.csv'),
               str(out/f'{name}-summary.csv'), str(path), *map(str, sizes)]
    print('Running', name, 'sizes', sizes, flush=True)
    with (out/f'{name}.log').open('w') as log:
        subprocess.run(command, cwd=root, stdout=log, stderr=log, check=True)
    return list(csv.DictReader((out/f'{name}-summary.csv').open()))

grid = [('register', 0, 0, 0)] + [
    (f'tile_{m}_{n}_{k}', m, n, k)
    for m, n, k in itertools.product([32, 64, 128], [64, 128, 256], [64, 128, 256])]
rows = run('grid', grid, [2048])
ranked = sorted((r for r in rows if r['configuration'] != 'register'),
                key=lambda r: (float(r['median_ms']), *(int(r[x]) for x in ['mc','nc','kc'])))
top = [tuple(int(r[x]) for x in ['mc','nc','kc']) for r in ranked[:3]]
selection = {'selected': top[0], 'top_three': top, 'selected_before_validation': datetime.now().astimezone().isoformat()}
(out/'selection.json').write_text(json.dumps(selection, indent=2)+'\n')
print('Frozen selection:', selection, flush=True)
core = [('register',0,0,0), ('cache_default',64,128,128), ('cache_selected',*top[0])]
run('scan', core, metadata['scan_sizes'])
validation = core + [('runner_up_2',*top[1]), ('runner_up_3',*top[2]), ('mn_default',64,128,0)]
if top[0][:2] != (64,128):
    validation += [('mn_selected',top[0][0],top[0][1],0)]
run('validation', validation, metadata['validation_sizes'])
metadata['completed_at'] = datetime.now().astimezone().isoformat()
(out/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
print('Complete:', out, flush=True)
