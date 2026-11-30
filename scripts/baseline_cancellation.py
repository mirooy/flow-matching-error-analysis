"""Post-hoc exact finite-direction quantile-space identity on saved baseline endpoints."""
import numpy as np,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];old=ROOT/'runs/baseline/core';out=ROOT/'runs/regularization'
rows=[]
for dest in sorted(old.glob('*')):
 if not (dest/'endpoints.npz').exists():continue
 d,seed,m=dest.name.split('_');data=np.load(old/'shared'/f'{d}_evaluation_inputs.npz');ep=np.load(dest/'endpoints.npz');u=data['directions'];u=u/np.linalg.norm(u,axis=1,keepdims=True)
 r=np.sort(ep['reference']@u.T,axis=0);y=np.sort(data['target']@u.T,axis=0);b=r-y
 for k in ep.files:
  if k=='reference':continue
  dd=np.sort(ep[k]@u.T,axis=0)-r
  rows.append(dict(model=dest.name,solver=k,rmse=np.sqrt(np.mean(np.sum((ep[k]-ep['reference'])**2,1))),reference_sw2=np.sqrt(np.mean(b*b)),low_sw2=np.sqrt(np.mean((b+dd)**2)),sw_discretization_squared=np.mean(dd*dd),cross_term=2*np.mean(b*dd),identity_residual=np.mean((b+dd)**2)-np.mean(b*b)-np.mean(dd*dd)-2*np.mean(b*dd)))
with (out/'baseline_quantile_cancellation.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps([r for r in rows if r['model']=='gmm_43_independent' and r['solver'] in ['heun_8','heun_16']],indent=2))
