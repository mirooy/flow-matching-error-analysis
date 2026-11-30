"""Exact marginal regression error on empirical-target Independent-CFM query distribution.
OT has no matching analytic marginal in this experiment and is not assigned an invented value.
"""
import json
import numpy as np
import torch
from robustness_common import ROOT,BASE,model,target_data,save_csv
from fmdynamics.synthetic import exact_independent_moments
C=json.loads((ROOT/'configs/synthetic/robustness/tasks.json').read_text());torch.set_num_threads(1);rows=[]
for name in ['gmm','moons']:
 target=target_data(name,10000,31415).double();g=torch.Generator().manual_seed(64001);xs=[];ts=[];means=[];vars=[]
 for t in [.1,.3,.5,.7,.9]:
  z=torch.randn(128,2,generator=g,dtype=torch.float64);y=target[torch.randint(len(target),(128,),generator=g)]
  x=(1-t)*z+t*y+.1*torch.randn(128,2,generator=g,dtype=torch.float64)
  mean,var=exact_independent_moments(x,t,target,.1);xs.append(x);ts.append(torch.full((128,1),t,dtype=torch.float64));means.append(mean);vars.append(var)
 x=torch.cat(xs);tt=torch.cat(ts);mean=torch.cat(means);var=torch.cat(vars)
 for task in C:
  if task['family']!='budget' or task['method']!='independent' or task['dataset']!=name:continue
  for steps in task['checkpoints']:
   net=model(64).double();net.load_state_dict(torch.load(BASE/'training'/task['id']/str(steps)/'model.pt',weights_only=True))
   with torch.no_grad():err=(net(tt,x)-mean).square().sum(1).numpy()
   for k,t in enumerate([.1,.3,.5,.7,.9]):
    sl=slice(k*128,(k+1)*128);approx=float(err[sl].mean());irreduc=float(var[sl].mean())
    rows.append(dict(dataset=name,seed=task['seed'],method='independent',lam=task['lam'],steps=steps,time=t,queries=128,approximation_error=approx,conditional_variance=irreduc,expected_cfm_sum=approx+irreduc))
 np.savez_compressed(BASE/f'{name}_field_queries.npz',x=x.numpy(),t=tt.numpy(),conditional_mean=mean.numpy(),conditional_variance=var.numpy())
save_csv(BASE/'analytic_field_error.csv',rows);print('Analytic field error rows:',len(rows))
