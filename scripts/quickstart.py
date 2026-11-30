"""CPU demonstration using the research operations; never overwrites recorded results."""
import csv,json,time
from pathlib import Path
import numpy as np
import torch
from fmdynamics.core import integrate_fixed,sliced_w2
from fmdynamics.synthetic import train,dataset
from baseline_evaluate import reference
ROOT=Path(__file__).resolve().parents[1]

def main():
 start=time.perf_counter();torch.set_num_threads(1)
 out=ROOT/'runs/quickstart';out.mkdir(parents=True,exist_ok=True)
 z=torch.zeros(8,1,dtype=torch.float64);exact=z+2;target=z+1;rows=[]
 for n in [1,2,4,8,16,32]:
  end,nfe=integrate_fixed(lambda t,x:torch.ones_like(x)*(1+2*t),z,n,'euler')
  rmse=float((end[-1]-exact).square().mean().sqrt());w2=float((end[-1]-target).square().mean().sqrt())
  assert abs(rmse-1/n)<1e-12 and abs(w2-(1-1/n))<1e-12
  rows.append(dict(nfe=nfe,endpoint_rmse=rmse,target_w2=w2))
 with (out/'gaussian_counterexample.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 c=json.loads((ROOT/'configs/reproduction/quickstart.json').read_text());learned=[]
 g=torch.Generator().manual_seed(20261127);noise=torch.randn(32,2,generator=g,dtype=torch.float64)
 directions=torch.randn(32,2,generator=g,dtype=torch.float64);y=dataset('gmm',1000,31417)[:32].double()
 for method in ['independent','ot']:
  net,training=train(c,'gmm',42,method,None);net=net.double().eval()
  refs=[reference(net,noise,np.array([1.]),*tol)[0][-1] for tol in [(1e-7,1e-9,.1),(1e-9,1e-11,.05)]]
  delta=float(np.sqrt(np.mean(np.sum((refs[1]-refs[0])**2,axis=1))));assert delta<1e-6
  for solver in ['euler','heun']:
   with torch.no_grad():end,nfe=integrate_fixed(net,noise,8 if solver=='euler' else 4,solver)
   learned.append(dict(method=method,solver=solver,nfe=nfe,reference_delta=delta,endpoint_rmse=float(np.sqrt(np.mean(np.sum((end[-1].numpy()-refs[1])**2,axis=1)))),sw2=float(sliced_w2(end[-1],y,directions))))
 result={'purpose':'New lightweight demonstration, not paper measurements','seconds':time.perf_counter()-start,'trained_models':learned}
 (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
