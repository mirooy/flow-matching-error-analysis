import argparse,json,time
from cache_integrity import identity,valid_cache,write_receipt
from pathlib import Path
import numpy as np
import torch
from robustness_common import ROOT,BASE,model,target_data,save_csv
from fmdynamics.synthetic import pair_batch
from fmdynamics.core import acceleration

def run(task,benchmark=False):
 torch.set_num_threads(1);torch.manual_seed(task['seed']);net=model(task['width']);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
 rg=[torch.Generator().manual_seed(task['seed']+i) for i in [1000,2000,3000]]
 target=target_data(task['dataset'],10000,31415,task['regime']);rows=[];start=time.perf_counter();ctotal=0
 dest=BASE/'training'/task['id'];nsteps=100 if benchmark else max(task['checkpoints'])
 expected=identity(ROOT/'configs/synthetic/robustness/tasks.json',ROOT/'configs/synthetic/robustness/tasks.json',dict(task=task,stage='training_from_scratch'))
 required=['complete.json','task.json','training.csv']+[f'{step}/{name}' for step in task['checkpoints'] for name in ['model.pt','resume_state.pt','training.json']]
 if not benchmark:
  if valid_cache(dest,expected,required):return json.loads((dest/'complete.json').read_text())
  dest.mkdir(parents=True,exist_ok=True);(dest/'task.json').write_text(json.dumps(task,indent=2))
 for step in range(nsteps):
  x0,x1,ct,raw,cost=pair_batch(target,task['batch'],rg[0],task['method']);ctotal+=ct
  t=torch.rand(len(x0),1,generator=rg[1]);eps=torch.randn(x0.shape,generator=rg[2]);x=(1-t)*x0+t*x1+.1*eps
  cfm=(net(t,x)-(x1-x0)).square().mean();acc=acceleration(net,t,x).square().mean() if task['lam'] or step%100==0 else None
  loss=cfm+(task['lam']*acc if task['lam'] else 0)
  if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  rows.append(dict(step=step+1,cfm=float(cfm.detach()),acc=float(acc.detach()) if acc is not None else '',transport=cost,coupling_seconds=ct))
  if not benchmark and step+1 in task['checkpoints']:
   out=dest/str(step+1);out.mkdir(parents=True,exist_ok=True)
   torch.save(net.state_dict(),out/'model.pt')
   torch.save(dict(optimizer=opt.state_dict(),rng=[g.get_state() for g in rg],torch_rng=torch.get_rng_state(),step=step+1),out/'resume_state.pt')
   summary=dict(**task,steps=step+1,training_seconds=time.perf_counter()-start,coupling_seconds=ctotal)
   (out/'training.json').write_text(json.dumps(summary,indent=2));save_csv(dest/'training.csv',rows)
 result=dict(**task,steps=nsteps,training_seconds=time.perf_counter()-start,coupling_seconds=ctotal)
 if not benchmark:
  (dest/'complete.json').write_text(json.dumps(result,indent=2));write_receipt(dest,expected,required)
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--id');p.add_argument('--benchmark',action='store_true');a=p.parse_args()
 tasks=json.loads((ROOT/'configs/synthetic/robustness/tasks.json').read_text())
 if a.benchmark:
  cases=[]
  for method in ['independent','ot']:
   for lam in [0,1]:
    for batch,width in [(256,64),(64,64),(256,32)]:
     task=dict(id='benchmark',dataset='gmm',seed=900,method=method,lam=lam,regime='base',batch=batch,width=width,checkpoints=[100]);cases.append(run(task,True))
  (ROOT/'experiments/robustness/train_benchmark.json').write_text(json.dumps(cases,indent=2));print(json.dumps(cases))
 else:print(json.dumps(run(next(t for t in tasks if t['id']==a.id))),flush=True)
