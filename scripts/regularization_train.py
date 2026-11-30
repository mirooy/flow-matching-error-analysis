"""Exact differentiable acceleration penalty, no detached tangent; paired RNG across lambda."""
import argparse,json,time,csv,sys
from pathlib import Path
import numpy as np
import torch
from fmdynamics.synthetic import Velocity,dataset,pair_batch
from fmdynamics.core import acceleration
ROOT=Path(__file__).resolve().parents[1]
def model(width=64):
    net=Velocity(width)
    for i,m in enumerate(net.net):
        if isinstance(m,torch.nn.SELU):net.net[i]=torch.nn.SiLU()
    return net

def run(c,name,seed,method,lam,steps=None,save=True):
    torch.set_num_threads(1);torch.manual_seed(seed)
    dev=c['device']
    if dev.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    net=model(c['width']).to(dev);opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    target=dataset(name,c['train_samples'],c['data_seed'])
    rg=[torch.Generator().manual_seed(seed+i) for i in [1000,2000,3000]]
    rows=[];start=time.perf_counter();coupling=0
    for step in range(steps or c['steps']):
        x0,x1,ct,raw,cost=pair_batch(target,c['batch_size'],rg[0],method,dev);coupling+=ct
        t=torch.rand(len(x0),1,generator=rg[1]).to(dev);eps=torch.randn(x0.shape,generator=rg[2]).to(dev)
        x=(1-t)*x0+t*x1+c['sigma']*eps
        cfm=(net(t,x)-(x1-x0)).square().mean()
        # Full acceleration measured only periodically at lambda zero, to preserve baseline compute.
        acc=acceleration(net,t,x).square().mean() if lam or step%100==0 else None
        loss=cfm+(lam*acc if lam else 0)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if dev.startswith('cuda'):torch.cuda.synchronize()
        rows.append(dict(step=step+1,cfm=float(cfm.detach()),acc=float(acc.detach()) if acc is not None else '',weighted_ratio=float(lam*acc.detach()/cfm.detach()) if acc is not None else '',transport=cost,coupling_seconds=ct))
    summary=dict(dataset=name,seed=seed,method=method,lam=lam,steps=len(rows),seconds=time.perf_counter()-start,coupling_seconds=coupling,cfm_last500=float(np.mean([r['cfm'] for r in rows[-500:]])),acc_last500=float(np.mean([r['acc'] for r in rows[-500:] if r['acc']!=''])),transport=float(np.mean([r['transport'] for r in rows])))
    if save:
        dest=ROOT/c['output']/f'{name}_{seed}_{method}_{lam:g}';dest.mkdir(parents=True,exist_ok=False)
        torch.save(net.cpu().state_dict(),dest/'model.pt')
        (dest/'training.json').write_text(json.dumps(summary,indent=2))
        with (dest/'training.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/synthetic/regularization/cpu.json');p.add_argument('--dataset');p.add_argument('--seed',type=int);p.add_argument('--method');p.add_argument('--lam',type=float);p.add_argument('--benchmark',action='store_true');a=p.parse_args();c=json.loads((ROOT/a.config).read_text())
    if a.benchmark:
        rows=[run(c,d,900,m,l,steps=150,save=False) for d in c['datasets'] for m in ['independent','ot'] for l in [0,.01,1.]]
        (ROOT/'experiments/regularization/benchmark.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
    else:print(json.dumps(run(c,a.dataset,a.seed,a.method,a.lam)),flush=True)
