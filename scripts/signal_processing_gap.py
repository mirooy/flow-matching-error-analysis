"""One-factor CPU investigation; preserves historical configurations and results.
Run with PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
Reference and all evaluation inputs are identical across arms. No model selection.
"""
import argparse,json,csv,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from fmdynamics.synthetic import train,Velocity,dataset,w2_squared
from fmdynamics.core import sliced_w2
from baseline_evaluate import reference
ROOT=Path(__file__).resolve().parents[1]
def job(args):
 arm,seed,c=args;torch.set_num_threads(1)
 dest=ROOT/'runs/signal_processing'/arm/str(seed);dest.parent.mkdir(parents=True,exist_ok=True)
 lock=dest.parent/(str(seed)+'_config.json')
 if lock.exists():
  if json.loads(lock.read_text())!=c:raise RuntimeError('Configuration mismatch: use a fresh run directory')
 else:lock.write_text(json.dumps(c,indent=2))
 if not (dest/'model.pt').exists():train(c,'moons',seed,'ot',dest)
 if (dest/'evaluation.json').exists():return json.loads((dest/'evaluation.json').read_text())
 net=Velocity(c['width']).double();net.load_state_dict(torch.load(dest/'model.pt',weights_only=True));net.eval()
 g=torch.Generator().manual_seed(20261127)
 z=torch.randn(512,2,generator=g,dtype=torch.float64);directions=torch.randn(128,2,generator=g,dtype=torch.float64)
 target=dataset('moons',1000,c['data_seed']+2)[:512].double()
 grid=np.linspace(0,1,257);last=None;attempts=[]
 for rt,at,h in [(1e-7,1e-9,.1),(1e-9,1e-11,.05),(1e-11,1e-13,.025),(1e-12,1e-14,.0125)]:
  path,info=reference(net,z,grid,rt,at,h)
  delta=float(np.sqrt(np.mean(np.sum((path[-1]-last)**2,1)))) if last is not None else None
  info['endpoint_rmse_change']=delta;attempts.append(info);last=path[-1].copy()
  if delta is not None and delta<=1e-7:break
 if delta is None or delta>1e-7:raise RuntimeError('Reference did not converge')
 with torch.no_grad():v=np.stack([net(torch.tensor(t,dtype=torch.float64),torch.from_numpy(x)).numpy() for t,x in zip(grid,path)])
 e=np.trapz(np.sum(v*v,2),grid,axis=0);coarse=np.trapz(np.sum(v[::2]*v[::2],2),grid[::2],axis=0)
 denom=w2_squared(z.numpy(),target.numpy());tr=json.loads((dest/'training.json').read_text())
 r=dict(arm=arm,seed=seed,batch=c['batch_size'],steps=c['steps'],npe64=abs(float(e[:64].mean())-denom)/denom,npe512=abs(float(e.mean())-denom)/denom,path_energy64=float(e[:64].mean()),path_energy512=float(e.mean()),denominator_w2_squared=denom,reference_sw2=float(sliced_w2(torch.from_numpy(path[-1]),target,directions)),reference_w2=np.sqrt(w2_squared(path[-1],target.numpy())),reference_delta=delta,reference_converged=True,energy_quadrature_change=float(abs(e.mean()-coarse.mean())),training_seconds=tr['training_seconds'],coupling_seconds=tr['coupling_seconds'],evaluation_seconds=sum(x['wall_seconds'] for x in attempts))
 (dest/'evaluation.json').write_text(json.dumps(r,indent=2));(dest/'reference.json').write_text(json.dumps(attempts,indent=2));print(r,flush=True);return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);a=p.parse_args()
 protocol=json.loads((ROOT/'configs/signal_processing/gap.json').read_text());base=json.loads((ROOT/'configs/reproduction/cpu.json').read_text())
 jobs=[]
 for arm,changes in protocol['arms'].items():
  for seed in protocol['seeds']:jobs.append((arm,seed,dict(base,**changes)))
 with ProcessPoolExecutor(a.workers) as pool:rows=list(pool.map(job,jobs))
 out=ROOT/'results/signal_processing';out.mkdir(exist_ok=True)
 with (out/'gap_seed_results.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 sums=[]
 for arm in protocol['arms']:
  rr=[r for r in rows if r['arm']==arm];r={'arm':arm,'n':len(rr)}
  for key in ['npe64','npe512','reference_sw2','reference_w2','training_seconds','coupling_seconds','evaluation_seconds']:
   vals=[q[key] for q in rr];r[key+'_mean']=float(np.mean(vals));r[key+'_sd']=float(np.std(vals,ddof=1))
  sums.append(r)
 (out/'gap_summary.json').write_text(json.dumps(sums,indent=2))
