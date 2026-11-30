"""Four CPU workers; evaluation sequential for interpretable sampling timings."""
import os,sys,json,subprocess,itertools,argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','validation','test']);a=p.parse_args()
c=json.loads((ROOT/'configs/synthetic/regularization/cpu.json').read_text());env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONPATH=str(ROOT/'src'))
base=ROOT/c['output'];base.mkdir(parents=True,exist_ok=True)
(ROOT/'experiments/regularization').mkdir(parents=True,exist_ok=True)
def train(task):
    d,s,m,l=task;dest=base/f'{d}_{s}_{m}_{l:g}'
    if (dest/'training.json').exists():return
    with (ROOT/f'experiments/regularization/train_{dest.name}.log').open('w') as log:
        subprocess.run([sys.executable,str(ROOT/'scripts/regularization_train.py'),'--dataset',d,'--seed',str(s),'--method',m,'--lam',str(l)],env=env,check=True,stdout=log,stderr=log)
    print('trained',dest.name,flush=True)
if a.stage=='train':
    tasks=list(itertools.product(c['datasets'],c['seeds'],['independent','ot'],c['lambdas']))
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(train,tasks))
else:
    from regularization_evaluate import evaluate
    import numpy as np
    import torch
    from fmdynamics.synthetic import dataset
    shared=base/'shared';shared.mkdir(parents=True,exist_ok=True)
    n=c[a.stage+'_samples'];g=torch.Generator().manual_seed(c[a.stage+'_noise_seed'])
    z=torch.randn(n,2,generator=g,dtype=torch.float64);dirs=torch.randn(c['projections'],2,generator=g,dtype=torch.float64)
    for d in c['datasets']:
        target=dataset(d,1000,c[a.stage+'_target_seed'])[:n]
        np.savez_compressed(shared/f'{d}_{a.stage}.npz',z=z.numpy(),directions=dirs.numpy(),target=target.numpy())
    if a.stage=='test':selection=json.loads((base/'selection.json').read_text())
    for dest in sorted(base.glob('*')):
        if not (dest/'training.json').exists():continue
        tr=json.loads((dest/'training.json').read_text())
        if a.stage=='test' and tr['lam'] not in [0,c['primary_lambda'],selection[tr['dataset']+'_'+tr['method']]['selected_lambda']]:continue
        evaluate(dest,a.stage,c)
