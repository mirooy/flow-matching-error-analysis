import json,time,hashlib,csv
from pathlib import Path
import numpy as np
import torch
from scipy.integrate import solve_ivp
from medical_diagnostics import feature_mmd2,trajectory_diagnostics
from scipy.spatial.distance import pdist
from medical_model import UNet,features,fixed
from robustness_common import decompose,save_csv,read_csv
ROOT=Path(__file__).resolve().parents[1]
DEADLINE=float('inf')
def check_deadline():
 if time.perf_counter()>DEADLINE:raise RuntimeError('Compute time budget exhausted')
def load_data():
 p=ROOT/'data/medical/organamnist.npz';meta=json.loads((ROOT/'experiments/medical/official_metadata.json').read_text())
 assert hashlib.md5(p.read_bytes()).hexdigest()==meta['MD5']
 with np.load(p) as a:
  for split,n in meta['n_samples'].items():assert a[split+'_images'].shape==(n,28,28)
  return {s:torch.from_numpy(a[s+'_images'].copy()).unsqueeze(1).float()/127.5-1 for s in ['train','val','test']}
def config(path):return json.loads(Path(path).read_text())
def sync(device):
 if device.type=='cuda':torch.cuda.synchronize()
 elif device.type=='mps':torch.mps.synchronize()
def select_device(request):
 if request=='auto':request='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
 if request=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; refusing silent CPU fallback')
 if request=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
 return torch.device(request)
def reprs(x):return {'pixel':x.flatten(1).detach().cpu().numpy(),'feature':features(x).detach().cpu().numpy()}
# Identical normalized projection directions ensure comparable finite-sliced metrics.
def dirs(c):
 rng=np.random.default_rng(c['direction_seed']);out={}
 for space,dim in [('pixel',784),('feature',245)]:
  u=rng.standard_normal((c['projections'],dim));out[space]=u/np.linalg.norm(u,axis=1,keepdims=True)
 return out
@torch.no_grad()
def reference(net,z,low,device):
 """Independent adaptive integration per image; avoids batch-size dependent tolerance averaging."""
 old=None;ladder=[];start=time.perf_counter();net=net.double()
 # MPS float64 is unsupported: reference on CPU, low solver comparison also CPU float64.
 for rt,at,h in [(1e-5,1e-7,.1),(1e-7,1e-9,.05),(1e-9,1e-11,.025),(1e-11,1e-13,.0125)]:
  endpoints=[];nfe=[]
  for zi in z:
   def fun(t,y):
    check_deadline();return net(t,torch.as_tensor(y,device=device).reshape(1,1,28,28)).cpu().numpy().ravel()
   sol=solve_ivp(fun,(0.,1.),zi.cpu().numpy().ravel(),method='DOP853',rtol=rt,atol=at,max_step=h)
   if not sol.success:raise RuntimeError(sol.message)
   endpoints.append(sol.y[:,-1].reshape(1,28,28));nfe.append(sol.nfev)
  ref=torch.as_tensor(np.stack(endpoints),device=device);entry={'rtol':rt,'atol':at,'max_step':h,'nfe_per_image':nfe}
  if old is not None:
   delta=(ref-old).flatten(1).norm(dim=1);point_low=torch.stack([(x-ref).flatten(1).norm(dim=1) for x in low.values()]).min(0).values
   # Per-image criterion prevents a few poorly converged images hiding in a batch average.
   tol=torch.minimum(torch.full_like(point_low,1e-5),point_low*.01)
   entry.update(endpoint_rms=float(delta.square().mean().sqrt()),endpoint_max=float(delta.max()),threshold_min=float(tol.min()),converged=bool((delta<=tol).all()))
  ladder.append(entry);old=ref
  if entry.get('converged'):return ref,{'ladder':ladder,'seconds':time.perf_counter()-start,'converged':True}
 raise RuntimeError('Reference convergence failed: '+json.dumps(ladder))
# Conditional regression target X1-X0 has conditional mean equal to the marginal velocity.
def train_step(net,opt,data,c,g,device):
 idx=torch.randint(len(data),(c['batch'],),generator=g);y=data[idx].to(device);z=torch.randn(y.shape,generator=g).to(device);t=torch.rand((len(y),1,1,1),generator=g).to(device);eps=torch.randn(y.shape,generator=g).to(device)
 x=(1-t)*z+t*y+c['sigma']*eps;loss=(net(t,x)-(y-z)).square().mean()
 if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
 opt.zero_grad(set_to_none=True);loss.backward();opt.step();return float(loss.detach())
# Shared initial particles isolate numerical error; independently sorted projections measure distribution discrepancy.
def run_eval(net,c,z,target,device):
 net=net.double().to(device).eval();z=z.double().to(device);low={};timings={}
 with torch.no_grad():
  for solver in ['euler','heun']:
   for n in c['nfe']:
    sync(device);t=time.perf_counter();low[f'{solver}_{n}']=fixed(net,z,solver,n);sync(device);timings[f'{solver}_{n}']=time.perf_counter()-t
 ref,info=reference(net,z,low,device);rr=reprs(ref);yy=reprs(target.double());u=dirs(c);rows=[]
 # Bandwidth is deterministic training-only; never chosen using generated/test quality.
 train=load_data()['train'];ix=np.random.default_rng(75000).choice(len(train),512,replace=False)
 bw=max(float(np.median(pdist(reprs(train[ix].double())['feature']))),1e-12)
 start=time.perf_counter();coarse=trajectory_diagnostics(net,z,check_deadline,32);fine=trajectory_diagnostics(net,z,check_deadline,64)
 info['mechanistic_diagnostics']={'coarse':coarse,'fine':fine,'seconds':time.perf_counter()-start,'reference_path':False}
 info['feature_mmd_bandwidth']=bw
 secondary={**fine,'diagnostic_seconds':info['mechanistic_diagnostics']['seconds']}
 for key in ['material_acceleration_squared','velocity_variation']:
  secondary[key+'_relative_grid_change']=abs(fine[key]-coarse[key])/max(abs(fine[key]),1e-12)

 for k,x in low.items():
  solver,n=k.split('_');err=(x-ref).flatten(1).norm(dim=1);rmse=float(err.square().mean().sqrt());xx=reprs(x)
  for space in ['pixel','feature']:
   d=decompose(xx[space],rr[space],yy[space],u[space]);rows.append(dict(solver=solver,nfe=int(n),space=space,endpoint_rmse_l2=rmse,endpoint_rmse_per_pixel=rmse/28,sw2=d['total_error_squared']**.5,reference_sw2=d['model_error_squared']**.5,**d,sampling_seconds=timings[k],**secondary,feature_mmd2=feature_mmd2(xx['feature'],yy['feature'],bw),reference_feature_mmd2=feature_mmd2(rr['feature'],yy['feature'],bw),feature_mmd_bandwidth=bw))
 endpoints={k:x.cpu().numpy() for k,x in low.items()};endpoints.update(source=z.cpu().numpy(),target=target.numpy(),reference=ref.cpu().numpy(),pixel_directions=u['pixel'],feature_directions=u['feature'])
 return rows,info,endpoints
