"""Synthetic conditional flow matching and adapted baseline reproduction."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

class Velocity(torch.nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.net=torch.nn.Sequential(torch.nn.Linear(3,width),torch.nn.SELU(),torch.nn.Linear(width,width),torch.nn.SELU(),torch.nn.Linear(width,width),torch.nn.SELU(),torch.nn.Linear(width,2))
    def forward(self,t,x):
        if t.ndim==0:t=t.expand(len(x),1)
        elif t.ndim==1:t=t[:,None]
        return self.net(torch.cat([t,x],1))

def dataset(name,n,seed):
    """Same distribution parameters as inspected sources, independent RNG realization."""
    rng=np.random.default_rng(seed)
    if name=='gmm':
        labels=np.arange(n)%8
        angles=(labels+1)*2*np.pi/8
        centers=5*np.column_stack([np.cos(angles),np.sin(angles)])
        component_shift=rng.normal(size=(8,2))*1e-4
        x=centers+rng.normal(size=(n,2))+component_shift[labels]
    elif name=='moons':
        outer=n//2; inner=n-outer
        a=np.linspace(0,np.pi,outer);b=np.linspace(0,np.pi,inner)
        x=np.concatenate([np.column_stack([np.cos(a),np.sin(a)]),np.column_stack([1-np.cos(b),.5-np.sin(b)])])
        x+=rng.normal(scale=.05,size=x.shape)
        x*=2;x[:,0]-=1
    else:raise ValueError(name)
    return torch.tensor(x[rng.permutation(n)],dtype=torch.float32)

def pair_batch(target,batch,generator,method,device='cpu'):
    x0=torch.randn(batch,2,generator=generator)
    x1=target[torch.randint(len(target),(batch,),generator=generator)].cpu()
    start=time.perf_counter()
    pre_cost=float((x0-x1).square().sum(1).mean())
    if method=='ot':
        cost=torch.cdist(x0.double(),x1.double()).square().numpy()
        _,index=linear_sum_assignment(cost)
        x1=x1[index]
        # Balanced equal-mass assignment then uniform plan resampling, as upstream.
        select=torch.randint(batch,(batch,),generator=generator)
        plan_cost=float((x0-x1).square().sum(1).mean())
        x0,x1=x0[select],x1[select]
    else:plan_cost=pre_cost
    overhead=time.perf_counter()-start
    return x0.to(device),x1.to(device),overhead,pre_cost,plan_cost

def train(config,name,seed,method,out,steps=None):
    torch.set_num_threads(config['threads']);torch.manual_seed(seed)
    device=config['device']
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no fallback permitted')
    net=Velocity(config['width']).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    target=dataset(name,config['train_samples'],config['data_seed'])
    pair_rng=torch.Generator().manual_seed(seed+1000)
    time_rng=torch.Generator().manual_seed(seed+2000)
    eps_rng=torch.Generator().manual_seed(seed+3000)
    nsteps=steps or config['steps'];history=[];coupling_time=0.
    gpu_used=0.
    if device.startswith('cuda') and out is not None:
        gpu_used=sum(json.loads(p.read_text()).get('gpu_hours',0.) for p in Path(out).parent.glob('*/training.json'))
    gpu_remaining_seconds=3600*(config.get('max_gpu_hours',10)-gpu_used)
    start=time.perf_counter()
    for step in range(1,nsteps+1):
        if device.startswith('cuda') and time.perf_counter()-start>=gpu_remaining_seconds:
            raise RuntimeError('GPU-hour cap reached; incomplete run, no success claim')
        x0,x1,elapsed,pre,cost=pair_batch(target,config['batch_size'],pair_rng,method,device)
        coupling_time+=elapsed
        t=torch.rand(config['batch_size'],1,generator=time_rng).to(device)
        eps=torch.randn(config['batch_size'],2,generator=eps_rng).to(device)
        xt=(1-t)*x0+t*x1+config['sigma']*eps
        loss=(net(t,xt)-(x1-x0)).square().mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if device.startswith('cuda'):torch.cuda.synchronize()
        history.append({'step':step,'loss_per_dim':float(loss.detach()),'raw_pair_transport_cost':pre,'plan_transport_cost':cost,'resampled_transport_cost':float((x1-x0).square().sum(1).mean()),'elapsed_seconds':time.perf_counter()-start,'coupling_seconds':coupling_time})
    elapsed=time.perf_counter()-start
    summary={'dataset':name,'seed':seed,'method':method,'steps':nsteps,'training_seconds':elapsed,'coupling_seconds':coupling_time,'seconds_per_step':elapsed/nsteps,'gpu_hours':elapsed/3600 if device.startswith('cuda') else 0,'final_loss_per_dim':history[-1]['loss_per_dim']}
    if out is not None:
        out=Path(out);out.mkdir(parents=True,exist_ok=False)
        torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'model.pt')
        (out/'training.json').write_text(json.dumps(summary,indent=2))
        import csv
        with (out/'training.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    return net.cpu(),summary

def exact_independent_moments(x,t,target,sigma=.1):
    """Exact conditional U moments for a uniform finite target, Gaussian X0.
    No estimated regression or binning. Constant additive interpolation noise.
    """
    c=(1-t)**2+sigma**2
    logp=-torch.cdist(x,t*target).square()/(2*c)
    p=torch.softmax(logp,1)
    # U | xt,y has mean (1+t*(1-t)/c)*y - (1-t)/c*x.
    scale=1+t*(1-t)/c
    ey=p@target
    mean=scale*ey-(1-t)/c*x
    var_y=p@target.square().sum(1)-ey.square().sum(1)
    variance=scale**2*var_y+2*sigma**2/c
    return mean,variance

def bank_moments(x,t,x0,x1,sigma=.1):
    means=(1-t)*x0+t*x1;u=x1-x0
    logp=-torch.cdist(x,means).square()/(2*sigma*sigma)
    p=torch.softmax(logp,1)
    mean=p@u
    variance=p@u.square().sum(1)-mean.square().sum(1)
    ess=1/p.square().sum(1)
    return mean,variance.clamp_min(0),ess

def w2_squared(x,y):
    c=((x[:,None,:]-y[None,:,:])**2).sum(2)
    rows,cols=linear_sum_assignment(c)
    return float(c[rows,cols].mean())

def config_hash(config):return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
