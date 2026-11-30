import json,time,argparse
from cache_integrity import identity,valid_cache,write_receipt
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from robustness_common import ROOT,BASE,model,target_data,mode_stats,mmd2,decompose,save_csv
from baseline_evaluate import reference
from regularization_evaluate import jac
from fmdynamics.core import acceleration,integrate_fixed
from fmdynamics.synthetic import w2_squared
C=json.loads((ROOT/'configs/synthetic/robustness/protocol.json').read_text())

def evaluate(job,benchmark=False):
 out=BASE/'evaluations'/job['id']
 expected=identity(ROOT/'configs/synthetic/robustness/protocol.json',ROOT/job['checkpoint'],job)
 required=['complete.json','metrics.csv','endpoints.npz']+(['geometry.csv','within.csv','defect_time.csv','geometry.npz'] if job['geometry'] else [])
 if not benchmark and valid_cache(out,expected,required):return json.loads((out/'complete.json').read_text())
 out.mkdir(parents=True,exist_ok=True);start_all=time.perf_counter();torch.set_num_threads(1)
 net=model(job['width']).double();net.load_state_dict(torch.load(ROOT/job['checkpoint'],weights_only=True,map_location='cpu'));net.eval()
 split=job['split'];n=job['samples'];g=torch.Generator().manual_seed(C['noise_seed_base']+split)
 z=torch.randn(n,2,generator=g,dtype=torch.float64)
 dg=torch.Generator().manual_seed(C['direction_seed']);directions=torch.randn(C['projections'],2,generator=dg,dtype=torch.float64).numpy();directions/=np.linalg.norm(directions,axis=1,keepdims=True)
 # A common 4096-point shuffled held-out target pool makes nested sizes genuinely nested.
 target=target_data(job['dataset'],4096,C['target_seed_base']+split,job['regime'])[:n].double().numpy()
 train=target_data(job['dataset'],10000,31415,job['regime']).numpy();bw=float(np.median(pdist(train[:512])))
 low={};timings={}
 with torch.no_grad():
  for solver in ['euler','heun']:
   for nfe in C['nfe']:
    if solver=='heun' and nfe%2:continue
    t0=time.perf_counter();p,actual=integrate_fixed(net,z,nfe if solver=='euler' else nfe//2,solver)
    assert actual==nfe
    low[f'{solver}_{nfe}']=p[-1].numpy();timings[f'{solver}_{nfe}']=time.perf_counter()-t0
 grid=np.linspace(0,1,C['geometry_grid']) if job['geometry'] else np.array([0.,1.]);refs=[];old=None;converged=False
 for rt,at,h in [(1e-7,1e-9,.1),(1e-9,1e-11,.05),(1e-11,1e-13,.025),(1e-12,1e-14,.0125)]:
  path,info=reference(net,z,grid,rt,at,h)
  if old is not None:
   delta=np.linalg.norm(path[-1]-old,axis=1);threshold=float(min(1e-6,.01*min(np.sqrt(np.mean(np.sum((v-path[-1])**2,1))) for v in low.values())))
   info.update(endpoint_rmse=float(np.sqrt(np.mean(delta**2))),endpoint_max=float(delta.max()),threshold=threshold);converged=info['endpoint_rmse']<=threshold
  refs.append(info);old=path[-1].copy()
  if converged:break
 if not converged:
  (out/'failed_reference.json').write_text(json.dumps(refs,indent=2));raise RuntimeError('Reference did not converge '+job['id'])
 ref=path[-1];nn=min(512,n);refw=np.sqrt(w2_squared(ref[:nn],target[:nn]));refmmd=mmd2(ref[:nn],target[:nn],bw)
 refmode=mode_stats(ref,target,job['regime']) if job['dataset']=='gmm' else dict(mode_mass_tv='',mode_mass_tv_nominal='',mode_coverage='',off_mode_fraction='')
 common={k:job[k] for k in ['family','dataset','regime','seed','method','lam','width','batch','steps','split','samples']};common['id']=job['id']
 rows=[];errors={}
 for key,end in low.items():
  solver,nfe=key.split('_');err=np.linalg.norm(end-ref,axis=1);errors[key]=err
  dec=decompose(end,ref,target,directions);dec512=decompose(end[:nn],ref[:nn],target[:nn],directions)
  loww=np.sqrt(w2_squared(end[:nn],target[:nn]));numw=np.sqrt(w2_squared(end[:nn],ref[:nn])) if int(nfe) in [8,32] else ''
  rmse=float(np.sqrt(np.mean(err**2)));rmse512=float(np.sqrt(np.mean(err[:nn]**2)))
  assert abs(loww-refw)<=rmse512+1e-8
  if isinstance(numw,float):assert numw<=rmse512+1e-8
  assert np.sqrt(dec['numerical_distribution_squared'])<=np.sqrt(np.linalg.eigvalsh(directions.T@directions/len(directions))[-1])*rmse+1e-8
  md=mode_stats(end,target,job['regime']) if job['dataset']=='gmm' else dict(mode_mass_tv='',mode_mass_tv_nominal='',mode_coverage='',off_mode_fraction='')
  rows.append(dict(**common,solver=solver,nfe=int(nfe),rmse=rmse,sw2=np.sqrt(dec['total_error_squared']),reference_sw2=np.sqrt(dec['model_error_squared']),**dec,secondary_samples=nn,sw2_512=np.sqrt(dec512['total_error_squared']),reference_sw2_512=np.sqrt(dec512['model_error_squared']),w2=loww,reference_w2=refw,numerical_w2=numw,rmse_512=rmse512,mmd2=mmd2(end[:nn],target[:nn],bw),reference_mmd2=refmmd,mmd_bandwidth=bw,**md,reference_mode_mass_tv=refmode['mode_mass_tv'],reference_mode_coverage=refmode['mode_coverage'],reference_off_mode_fraction=refmode['off_mode_fraction'],sampling_seconds=timings[key]))
 save_csv(out/'metrics.csv',rows)
 np.savez_compressed(out/'endpoints.npz',source=z.numpy(),target=target,reference=ref,directions=directions,**low)
 summary=dict(**common,reference_converged=True,reference_ladder=refs,reference_sw2=rows[0]['reference_sw2'],reference_w2=refw,reference_mmd2=refmmd,reference_mode_mass_tv=refmode['mode_mass_tv'])
 if job['geometry']:
  m=C['geometry_samples'];vs=[];aa=[];jj=[]
  with torch.no_grad():
   for tt,xx in zip(grid,torch.tensor(path[:,:m])):
    t=xx.new_tensor(tt);vs.append(net(t,xx).numpy());aa.append(acceleration(net,t,xx).numpy());jj.append(jac(net,t,xx).numpy())
  vs=np.array(vs);aa=np.array(aa);jj=np.array(jj);a2=(aa*aa).sum(2);aint=np.trapz(a2,grid,axis=0);disp=path[-1,:m]-path[0,:m];norm=np.linalg.norm(disp,axis=1)
  geom=np.trapz(np.linalg.norm(vs,axis=2),grid,axis=0)/np.maximum(norm,1e-8)-1
  lognorm=np.linalg.eigvalsh((jj+jj.swapaxes(-1,-2))/2)[...,-1]
  diagnostics={};time_rows=[]
  for steps in [8,32]:
   stride=(len(grid)-1)//steps;xp=path[::stride,:m];vv=vs[::stride];j=jj[::stride];h=1/steps
   defect=xp[1:]-xp[:-1]-h*vv[:-1];contrib=[];P=np.broadcast_to(np.eye(2),(m,2,2)).copy()
   for k in range(steps-1,-1,-1):
    contrib.append(np.einsum('nij,nj->ni',P,-defect[k]));P=P@(np.eye(2)[None]+h*j[k])
   contrib=np.array(contrib[::-1]);pred=contrib.sum(0);actual=low[f'euler_{steps}'][:m]-ref[:m]
   magn=np.linalg.norm(defect,axis=2);prop=np.linalg.norm(contrib,axis=2);prednorm=np.linalg.norm(pred,axis=1)
   dd=dict(local_defect_sum=magn.sum(0),defect_time_centroid=(magn*(np.arange(steps)[:,None]+.5)/steps).sum(0)/np.maximum(magn.sum(0),1e-15),amplification=prop.sum(0)/np.maximum(magn.sum(0),1e-15),cancellation=prednorm/np.maximum(prop.sum(0),1e-15),predicted_error=prednorm,closure=np.linalg.norm(pred-actual,axis=1)/np.maximum(np.linalg.norm(actual,axis=1),1e-12))
   diagnostics[steps]=dd
   for k in range(steps):time_rows.append(dict(**common,nfe=steps,time=(k+.5)/steps,mean_local_defect=magn[k].mean(),mean_propagated_defect=prop[k].mean()))
  geomrows=[];corr=[]
  for i in range(m):
   r=dict(**common,trajectory=i,acceleration_squared=aint[i],geometric_excess=geom[i],displacement=norm[i],lognorm_integral=np.trapz(lognorm[:,i],grid),acceleration_time_centroid=np.trapz(a2[:,i]*grid,grid)/max(aint[i],1e-15))
   for steps in [8,32]:
    r.update({f'{k}_{steps}':float(v[i]) for k,v in diagnostics[steps].items()});r[f'error_{steps}']=errors[f'euler_{steps}'][i]
   geomrows.append(r)
  for steps in [8,32]:
   features=dict(acceleration=aint,geometry=geom,**diagnostics[steps])
   for k,v in features.items():corr.append(dict(**common,nfe=steps,predictor=k,rho=float(spearmanr(v,errors[f'euler_{steps}'][:m]).statistic)))
  save_csv(out/'geometry.csv',geomrows);save_csv(out/'within.csv',corr);save_csv(out/'defect_time.csv',time_rows)
  np.savez_compressed(out/'geometry.npz',times=grid,paths=path[:,:m],velocity=vs,acceleration=aa,jacobian=jj)
  summary.update(acceleration_squared=float(aint.mean()),geometric_excess=float(geom.mean()),propagated_defect8=float(diagnostics[8]['predicted_error'].mean()),quadrature_relative=float(abs(aint.mean()-np.trapz(a2[::2],grid[::2],axis=0).mean())/max(aint.mean(),1e-15)))
 summary['evaluation_seconds']=time.perf_counter()-start_all
 (out/'complete.json').write_text(json.dumps(summary,indent=2));print(job['id'],'converged',round(summary['evaluation_seconds'],2),flush=True)
 write_receipt(out,expected,required)
 return summary

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--id');p.add_argument('--benchmark',action='store_true');a=p.parse_args()
 jobs=json.loads((ROOT/'configs/synthetic/robustness/evaluations.json').read_text())
 if a.benchmark:
  j=next(j for j in jobs if j['family']=='robustness');j=dict(j,id='benchmark_evaluation');r=evaluate(j,True)
  (ROOT/'experiments/robustness/evaluation_benchmark.json').write_text(json.dumps(r,indent=2))
 else:evaluate(next(j for j in jobs if j['id']==a.id))
