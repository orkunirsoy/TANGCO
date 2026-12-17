"""Exercise the Global trainer on one training and one validation graph."""
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
d = root / 'build/smoke_global'
d.mkdir(parents=True, exist_ok=True)
folder = root / 'experiments/rq2_transferability'
cfg = json.loads((folder / 'config.json').read_text())
for split in ('train', 'val'):
    name = split + '_manifest'
    manifest = json.loads((root / cfg['graphs'][name]).read_text())
    manifest['jobs'] = manifest['jobs'][:1]
    path = d / (name + '.json')
    path.write_text(json.dumps(manifest))
    cfg['graphs'][name] = str(path)
cfg['training'].update(iters=2, device='cpu', batch_size=2, k_train=2,
                       k_val=2, tasks_per_step=1, val_every=1)
cfg['results_root'] = str(d)
(d / 'config.json').write_text(json.dumps(cfg))
subprocess.run([sys.executable, str(folder / 'run_global_tangcopre.py'),
                '--anchor', 'uniform', '--config', str(d / 'config.json'), '--force'], check=True)
