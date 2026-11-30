"""Same learned field, same exact curves/endpoints; only change the clock."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from fmdynamics.synthetic import Velocity
from fmdynamics.core import integrate_fixed,sliced_w2
p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=json.loads(Path(a.config).read_text());r=Path(__file__).resolve().parents[1];out=r/c['output'];torch.set_num_threads(c['threads'])
rows=[];alpha=.6
for d in sorted(out.glob('*')):
 if not d.is_dir() or not (d/'evaluation.json').exists():continue
 name,seed,method=d.name.split('_');evaluation=json.loads((d/'evaluation.json').read_text())
 net=Velocity(c['width']).double();net.load_state_dict(torch.load(d/'model.pt',weights_only=True));net.eval()
 inputs=np.load(out/'shared'/f'{name}_evaluation_inputs.npz');z=torch.from_numpy(inputs['z']);target=torch.from_numpy(inputs['target']);dirs=torch.from_numpy(inputs['directions']);ref=np.load(d/'endpoints.npz')['reference']
 def warped(t,x):return (1-alpha+2*alpha*t)*net((1-alpha)*t+alpha*t*t,x)
 baseline={(x['solver'],int(x['nfe'])):x for x in csv.DictReader((d/'solver_metrics.csv').open())}
 with torch.no_grad():
  for solver in ['euler','heun']:
   for nfe in c['nfe']:
    if solver=='heun' and nfe%2:continue
    path,_=integrate_fixed(warped,z,nfe if solver=='euler' else nfe//2,solver)
    error=float(np.sqrt(np.mean(np.sum((path[-1].numpy()-ref)**2,axis=1))))
    sw=float(sliced_w2(path[-1],target,dirs));b=baseline[(solver,nfe)]
    rows.append({'dataset':name,'seed':seed,'method':method,'solver':solver,'nfe':nfe,'alpha':alpha,'baseline_rmse':float(b['endpoint_rmse']),'warped_rmse':error,'baseline_sw2':float(b['sw2']),'warped_sw2':sw,'reference_sw2':evaluation['reference_sw2'],'reference_converged':evaluation['reference_converged']})
with (out/'timewarp.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Time-change controls:',len(rows))
