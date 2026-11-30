"""Shared-noise matched-NFE evaluation. Validation sweep, locked-selection test."""
import json,time,csv,argparse
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from regularization_train import model,ROOT
from baseline_evaluate import reference,save_csv
from fmdynamics.synthetic import dataset,w2_squared
from fmdynamics.core import acceleration,integrate_fixed,sliced_w2

def jac(net,t,x):
    return torch.stack([torch.func.jvp(lambda y:net(t,y),(x,),(torch.eye(2,dtype=x.dtype)[i].expand_as(x),))[1] for i in range(2)],dim=-1)

def evaluate(dest,split,c):
    out=dest/split
    if (out/'summary.json').exists():return
    out.mkdir(parents=True,exist_ok=True);tr=json.loads((dest/'training.json').read_text());torch.set_num_threads(1)
    net=model(c['width']).double();net.load_state_dict(torch.load(dest/'model.pt',weights_only=True,map_location='cpu'));net.eval()
    n=c[split+'_samples'];g=torch.Generator().manual_seed(c[split+'_noise_seed'])
    z=torch.randn(n,2,generator=g,dtype=torch.float64);dirs=torch.randn(c['projections'],2,generator=g,dtype=torch.float64)
    target=dataset(tr['dataset'],1000,c[split+'_target_seed'])[:n].double()
    shared=ROOT/c['output']/'shared';shared.mkdir(parents=True,exist_ok=True)
    # Unique shared arrays per dataset/split; concurrent writes avoided by driver initialization.
    low={};timings={}
    with torch.no_grad():
        for solver in ['euler','heun']:
            for nfe in c['nfe']:
                if solver=='heun' and nfe%2:continue
                times=[]
                for rep in range(3):
                    start=time.perf_counter();path,actual=integrate_fixed(net,z,nfe if solver=='euler' else nfe//2,solver);times.append(time.perf_counter()-start)
                assert actual==nfe
                low[f'{solver}_{nfe}']=path[-1].numpy();timings[f'{solver}_{nfe}']=float(np.median(times))
    grid=np.linspace(0,1,c['geometry_grid']);refs=[];old=None;converged=False
    for rt,at,h in [(1e-7,1e-9,.1),(1e-9,1e-11,.05),(1e-11,1e-13,.025),(1e-12,1e-14,.0125)]:
        path,info=reference(net,z,grid,rt,at,h)
        if old is not None:
            delta=np.linalg.norm(path[-1]-old,axis=1);threshold=min(1e-6,.01*min(np.sqrt(np.mean(np.sum((v-path[-1])**2,1))) for v in low.values()))
            info.update(endpoint_rmse=float(np.sqrt(np.mean(delta**2))),endpoint_max=float(delta.max()),threshold=float(threshold));converged=bool(info['endpoint_rmse']<=threshold)
        refs.append(info);old=path[-1].copy()
        if converged:break
    if not converged:raise RuntimeError('Unconverged reference '+str(dest))
    ref=path[-1];swref=float(sliced_w2(torch.from_numpy(ref),target,dirs));wref=np.sqrt(w2_squared(ref,target.numpy()))
    common={k:tr[k] for k in ['dataset','seed','method','lam']};common['split']=split
    rows=[];errors={}
    for key,end in low.items():
        solver,nfe=key.split('_');err=np.linalg.norm(end-ref,axis=1);errors[key]=err
        w=np.sqrt(w2_squared(end,target.numpy()));sw=float(sliced_w2(torch.from_numpy(end),target,dirs))
        rmse=float(np.sqrt(np.mean(err**2)))
        u=dirs.numpy();u=u/np.linalg.norm(u,axis=1,keepdims=True)
        b=np.sort(ref@u.T,axis=0)-np.sort(target.numpy()@u.T,axis=0)
        dd=np.sort(end@u.T,axis=0)-np.sort(ref@u.T,axis=0)
        disc2=float(np.mean(dd**2));cross=float(2*np.mean(b*dd))
        assert abs(sw**2-swref**2-disc2-cross)<1e-10
        assert abs(sw-swref)<=np.sqrt(np.linalg.eigvalsh(u.T@u/len(u))[-1])*rmse+1e-9
        assert abs(w-wref)<=rmse+1e-8
        rows.append(dict(**common,solver=solver,nfe=int(nfe),rmse=rmse,sw2=sw,reference_sw2=swref,w2=w,reference_w2=wref,sw_discretization_squared=disc2,sw_cross_term=cross,sampling_seconds=timings[key]))
    save_csv(out/'metrics.csv',rows)
    np.savez_compressed(out/'endpoints.npz',reference=ref,**low)
    m=c['geometry_samples'];x=torch.tensor(path[:,:m]);vs=[];aa=[];jj=[]
    with torch.no_grad():
        for tt,xx in zip(grid,x):
            t=xx.new_tensor(tt);vs.append(net(t,xx).numpy());aa.append(acceleration(net,t,xx).numpy());jj.append(jac(net,t,xx).numpy())
    vs=np.array(vs);aa=np.array(aa);jj=np.array(jj);disp=path[-1,:m]-path[0,:m]
    length=np.trapz(np.linalg.norm(vs,axis=2),grid,axis=0)
    a2=np.trapz((aa*aa).sum(2),grid,axis=0)
    geom=length/np.maximum(np.linalg.norm(disp,axis=1),1e-8)-1
    variation=np.trapz(((vs-disp[None])**2).sum(2),grid,axis=0)
    lognorm=np.linalg.eigvalsh((jj+jj.swapaxes(-1,-2))/2)[...,-1]
    jnorm=np.linalg.svd(jj,compute_uv=False)[...,0]
    # Exact reference-trajectory local Euler defects propagated with linearized Euler maps.
    # Approximation closure explicitly reported; no assertion of exact nonlinear decomposition.
    cancellation={};closure={};amplification={};predicted={}
    for steps in [8,32]:
        stride=(len(grid)-1)//steps;xp=path[::stride,:m];vv=vs[::stride];j=jj[::stride];h=1/steps
        defects=xp[1:]-xp[:-1]-h*vv[:-1];contrib=[];P=np.broadcast_to(np.eye(2),(m,2,2)).copy()
        for k in range(steps-1,-1,-1):
            contrib.append(np.einsum('nij,nj->ni',P,-defects[k]))
            P=P@(np.eye(2)[None]+h*j[k])
        contrib=np.array(contrib);summed=contrib.sum(0);actual=low[f'euler_{steps}'][:m]-ref[:m]
        predicted[str(steps)]=np.linalg.norm(summed,axis=1)
        amplification[str(steps)]=np.linalg.norm(contrib,axis=2).sum(0)/np.maximum(np.linalg.norm(defects,axis=2).sum(0),1e-15)
        cancellation[str(steps)]=np.linalg.norm(summed,axis=1)/np.maximum(np.linalg.norm(contrib,axis=2).sum(0),1e-15)
        closure[str(steps)]=np.linalg.norm(summed-actual,axis=1)/np.maximum(np.linalg.norm(actual,axis=1),1e-12)
    geomrows=[];cor=[]
    for i in range(m):
        geomrows.append(dict(**common,trajectory=i,acceleration_squared=a2[i],geometric_excess=geom[i],velocity_variation=variation[i],lognorm_integral=np.trapz(lognorm[:,i],grid),jacobian_norm_integral=np.trapz(jnorm[:,i],grid),predicted8=predicted['8'][i],predicted32=predicted['32'][i],amplification8=amplification['8'][i],amplification32=amplification['32'][i],cancellation8=cancellation['8'][i],cancellation32=cancellation['32'][i],closure8=closure['8'][i],closure32=closure['32'][i],euler8_error=errors['euler_8'][i],euler32_error=errors['euler_32'][i]))
    for predictor,values in [('acceleration',a2),('straightness',geom),('lognorm',np.trapz(lognorm,grid,axis=0)),('cancellation8',cancellation['8']),('amplification8',amplification['8']),('propagated_defect8',predicted['8'])]:
        cor.append(dict(**common,predictor=predictor,nfe=8,rho=float(spearmanr(values,errors['euler_8'][:m]).statistic)))
    save_csv(out/'geometry.csv',geomrows);save_csv(out/'within.csv',cor)
    np.savez_compressed(out/'geometry.npz',times=grid,paths=path[:,:m],velocities=vs,accelerations=aa,jacobians=jj,lognorm=lognorm)
    summary=dict(**common,reference_converged=converged,reference_ladder=refs,reference_sw2=swref,reference_w2=wref,acceleration_squared=float(a2.mean()),geometric_excess=float(geom.mean()),velocity_variation=float(variation.mean()),acceleration_quadrature_relative=float(abs(a2.mean()-np.trapz((aa[::2]**2).sum(2),grid[::2],axis=0).mean())/max(a2.mean(),1e-12)),cancellation8=float(cancellation['8'].mean()),closure8=float(closure['8'].mean()),closure32=float(closure['32'].mean()),training_seconds=tr['seconds'],transport=tr['transport'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(dest.name,split,'converged',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/synthetic/regularization/cpu.json');p.add_argument('--dest',required=True);p.add_argument('--split',choices=['validation','test'],required=True);a=p.parse_args();c=json.loads((ROOT/a.config).read_text());evaluate(Path(a.dest),a.split,c)
