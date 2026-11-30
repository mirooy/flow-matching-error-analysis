"""Reference convergence, geometry and explicit error separation for saved models."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.integrate import solve_ivp
from fmdynamics.synthetic import Velocity,dataset,w2_squared,pair_batch,exact_independent_moments,bank_moments
from fmdynamics.core import acceleration,integrate_fixed,sliced_w2

ROOT=Path(__file__).resolve().parents[1]

def save_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def variance_cache(c,name,method,shared):
    path=shared/f'{name}_{method}_moments.npz'
    if path.exists():return np.load(path)
    target=dataset(name,c['train_samples'],c['data_seed'])
    bank0=[];bank1=[];rng=torch.Generator().manual_seed(781)
    for _ in range(16384//c['batch_size']):
        a,b,*_=pair_batch(target,c['batch_size'],rng,method)
        bank0.append(a.double());bank1.append(b.double())
    a=torch.cat(bank0);b=torch.cat(bank1)
    arrays={k:[] for k in ['x','u','t','exact_mean','exact_variance','bank4096_mean','bank4096_variance','bank4096_ess','bank16384_mean','bank16384_variance','bank16384_ess']}
    rng=torch.Generator().manual_seed(782)
    for tt in [.1,.3,.5,.7,.9]:
        q0,q1,*_=pair_batch(target,c['batch_size'],rng,method)
        q0=q0.double();q1=q1.double()
        x=(1-tt)*q0+tt*q1+c['sigma']*torch.randn(q0.shape,generator=rng,dtype=torch.float64)
        arrays['x'].append(x.numpy());arrays['u'].append((q1-q0).numpy());arrays['t'].append(np.full((len(x),1),tt))
        if method=='independent':
            mean,var=exact_independent_moments(x,tt,target.double(),c['sigma'])
        else:mean=torch.full_like(x,float('nan'));var=x.new_full((len(x),),float('nan'))
        arrays['exact_mean'].append(mean.numpy());arrays['exact_variance'].append(var.numpy())
        for size in [4096,16384]:
            mean,var,ess=bank_moments(x,tt,a[:size],b[:size],c['sigma'])
            arrays[f'bank{size}_mean'].append(mean.numpy());arrays[f'bank{size}_variance'].append(var.numpy());arrays[f'bank{size}_ess'].append(ess.numpy())
    np.savez_compressed(path,**{k:np.concatenate(v) for k,v in arrays.items()})
    return np.load(path)

def reference(net,z,grid,rtol,atol,max_step):
    shape=z.shape
    def rhs(t,x):
        with torch.no_grad():return net(torch.tensor(t,dtype=torch.float64),torch.from_numpy(x.reshape(shape).copy())).numpy().ravel()
    start=time.perf_counter()
    sol=solve_ivp(rhs,(0,1),z.numpy().ravel(),method='DOP853',t_eval=grid,rtol=rtol,atol=atol,max_step=max_step)
    if not sol.success:raise RuntimeError(sol.message)
    return sol.y.T.reshape(len(grid),*shape),{'rtol':rtol,'atol':atol,'max_step':max_step,'nfe':sol.nfev,'wall_seconds':time.perf_counter()-start}

def evaluate(c,dest):
    outfile=dest/'evaluation.json'
    if outfile.exists():print('Evaluated:',dest.name,flush=True);return
    name,seed,method=dest.name.split('_');seed=int(seed)
    train=json.loads((dest/'training.json').read_text())
    torch.set_num_threads(c['threads'])
    net=Velocity(c['width']).double();net.load_state_dict(torch.load(dest/'model.pt',map_location='cpu',weights_only=True));net.eval()
    shared=dest.parent/'shared';shared.mkdir(parents=True,exist_ok=True)
    g=torch.Generator().manual_seed(20261127)
    z=torch.randn(c['eval_samples'],2,generator=g,dtype=torch.float64)
    directions=torch.randn(c['projections'],2,generator=g,dtype=torch.float64)
    target=dataset(name,1000,c['data_seed']+2)[:len(z)].double()
    target2=dataset(name,1000,c['data_seed']+3)[:len(z)].double()
    np.savez_compressed(shared/f'{name}_evaluation_inputs.npz',z=z.numpy(),target=target.numpy(),target2=target2.numpy(),directions=directions.numpy())
    endpoints={};low_times={}
    with torch.no_grad():
        for solver in ['euler','heun']:
            for nfe in c['nfe']:
                if solver=='heun' and nfe%2:continue
                start=time.perf_counter();p,actual=integrate_fixed(net,z,nfe if solver=='euler' else nfe//2,solver)
                assert actual==nfe
                endpoints[(solver,nfe)]=p[-1].numpy();low_times[(solver,nfe)]=time.perf_counter()-start
    grid=np.linspace(0,1,c['geometry_grid']);refs=[];old=None;converged=False
    for rtol,atol,h in [(1e-7,1e-9,.1),(1e-9,1e-11,.05),(3e-10,3e-12,.025),(1e-11,1e-13,.025),(1e-12,1e-14,.0125)]:
        path,info=reference(net,z,grid,rtol,atol,h)
        if old is not None:
            errors=[np.sqrt(np.mean(np.sum((v-path[-1])**2,axis=1))) for v in endpoints.values()]
            delta=np.linalg.norm(path[-1]-old,axis=1)
            info.update(endpoint_rmse=float(np.sqrt(np.mean(delta**2))),endpoint_max=float(delta.max()),acceptance_threshold=min(1e-6,.01*min(errors)))
            converged=bool(info['endpoint_rmse']<=info['acceptance_threshold'])
        refs.append(info);old=path[-1].copy();print(dest.name,'reference attempt',info,flush=True)
        if converged:break
    print(dest.name,'reference',converged,'nfe',refs[-1]['nfe'],flush=True)
    ref=path[-1];ref_sw=float(sliced_w2(torch.from_numpy(ref),target,directions))
    ref_w2sq=w2_squared(ref,target.numpy())
    metrics=[];per_errors={}
    for (solver,nfe),end in endpoints.items():
        e=np.linalg.norm(end-ref,axis=1);per_errors[f'{solver}_{nfe}']=e
        sw=float(sliced_w2(torch.from_numpy(end),target,directions));w2sq=w2_squared(end,target.numpy())
        metrics.append({'dataset':name,'seed':seed,'method':method,'solver':solver,'nfe':nfe,'endpoint_rmse':float(np.sqrt(np.mean(e*e))),'endpoint_mean':float(e.mean()),'sw2':sw,'w2':np.sqrt(w2sq),'w2_squared':w2sq,'reference_sw2':ref_sw,'reference_w2':np.sqrt(ref_w2sq),'delta_sw2_from_reference':sw-ref_sw,'solver_seconds':low_times[(solver,nfe)],'reference_converged':converged})
    save_csv(dest/'solver_metrics.csv',metrics)
    np.savez_compressed(dest/'endpoints.npz',reference=ref,**{f'{k[0]}_{k[1]}':v for k,v in endpoints.items()})
    count=c['geometry_samples'];states=torch.tensor(path[:,:count],dtype=torch.float64)
    vs=[];acc=[]
    with torch.no_grad():
        for t,x in zip(grid,states):
            tt=x.new_tensor(t);vs.append(net(tt,x).numpy());acc.append(acceleration(net,tt,x).numpy())
    vs=np.array(vs);acc=np.array(acc)
    speed=np.linalg.norm(vs,axis=2);speed2=speed**2
    tangent=(acc*vs).sum(2)/np.maximum(speed2,1e-12)
    perp=acc-tangent[:,:,None]*vs
    curvature=np.linalg.norm(perp,axis=2)/np.maximum(speed2,1e-12)
    valid=speed>=1e-6;curvature[~valid]=0
    disp=path[-1,:count]-path[0,:count];disp_norm=np.linalg.norm(disp,axis=1)
    integrands={'path_length':speed,'path_energy':speed2,'velocity_variation':((vs-disp[None])**2).sum(2),'acceleration_squared':(acc**2).sum(2),'acceleration_l1':np.linalg.norm(acc,axis=2),'curvature_integral':curvature,'normal_acceleration_squared':(perp**2).sum(2),'tangential_acceleration_squared':((acc-perp)**2).sum(2)}
    geom={};sensitivity={}
    for key,values in integrands.items():
        fine=np.trapz(values,grid,axis=0);coarse=np.trapz(values[::2],grid[::2],axis=0)
        geom[key]=fine;sensitivity[key]=float(np.mean(np.abs(fine-coarse))/(np.mean(np.abs(fine))+1e-12))
    geom['geometric_excess']=geom['path_length']/np.maximum(disp_norm,1e-8)-1
    geom['displacement_squared']=disp_norm**2
    geom['curvature_mask_fraction']=np.mean(~valid,axis=0)
    geom['near_zero_displacement']=(disp_norm<1e-8).astype(float)
    np.savez_compressed(dest/'geometry.npz',times=grid,paths=path[:,:count],velocities=vs,accelerations=acc,**geom,**{k:v[:count] for k,v in per_errors.items()})
    geometry_rows=[dict(dataset=name,seed=seed,method=method,trajectory=i,**{k:float(v[i]) for k,v in geom.items()},**{k:float(v[i]) for k,v in per_errors.items()} ) for i in range(count)]
    save_csv(dest/'geometry.csv',geometry_rows)
    bank=variance_cache(c,name,method,shared)
    with torch.no_grad():pred=net(torch.from_numpy(bank['t']),torch.from_numpy(bank['x'])).numpy()
    vr=[]
    for t in [.1,.3,.5,.7,.9]:
        ids=np.isclose(bank['t'][:,0],t);p=pred[ids];u=bank['u'][ids]
        row={'dataset':name,'seed':seed,'method':method,'time':t,'stochastic_cfm_loss_sum':float(np.mean(np.sum((p-u)**2,axis=1)))}
        if method=='independent':
            var=float(bank['exact_variance'][ids].mean());err=float(np.mean(np.sum((p-bank['exact_mean'][ids])**2,axis=1)))
            row.update(exact_conditional_variance=var,exact_model_error=err,exact_expected_loss=var+err)
        else:row.update(exact_conditional_variance='',exact_model_error='',exact_expected_loss='')
        for size in [4096,16384]:
            row[f'bank{size}_variance']=float(bank[f'bank{size}_variance'][ids].mean())
            row[f'bank{size}_model_residual']=float(np.mean(np.sum((p-bank[f'bank{size}_mean'][ids])**2,axis=1)))
            ess=bank[f'bank{size}_ess'][ids]
            row[f'bank{size}_ess_median']=float(np.median(ess));row[f'bank{size}_ess_lt10']=float((ess<10).mean())
            row[f'bank{size}_mean_rmse_vs_exact']=float(np.sqrt(np.mean(np.sum((bank[f'bank{size}_mean'][ids]-bank['exact_mean'][ids])**2,axis=1)))) if method=='independent' else ''
        vr.append(row)
    save_csv(dest/'variance_metrics.csv',vr)
    hist=list(csv.DictReader((dest/'training.csv').open()))
    transport=float(np.mean([float(h['plan_transport_cost']) for h in hist[-500:]]))
    source_target_cost=w2_squared(z.numpy(),target.numpy())
    summary={**train,'reference_converged':converged,'reference_attempts':refs,'reference_sw2':ref_sw,'reference_w2_squared':ref_w2sq,'reference_w2':float(np.sqrt(ref_w2sq)),
      'target_target_sw2':float(sliced_w2(target,target2,directions)),
      'transport_cost_last500':transport,'learned_endpoint_displacement_cost':float(((ref-z.numpy())**2).sum(1).mean()),
      'source_target_empirical_w2_squared':source_target_cost,
      'npe_empirical':abs(float(geom['path_energy'].mean())-source_target_cost)/source_target_cost,
      'geometry_means':{k:float(v.mean()) for k,v in geom.items()},'geometry_quadrature_relative_change':sensitivity,
      'loss_first500':float(np.mean([float(h['loss_per_dim']) for h in hist[:500]])),
      'loss_penultimate500':float(np.mean([float(h['loss_per_dim']) for h in hist[-1000:-500]])),
      'loss_last500':float(np.mean([float(h['loss_per_dim']) for h in hist[-500:]])),
      'evaluation_scope':'512 empirical points; geometry64; no population-quality guarantee'}
    outfile.write_text(json.dumps(summary,indent=2));print('DONE',dest.name,ref_sw,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--only');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args();c=json.loads(Path(a.config).read_text());out=ROOT/c['output']
    for index,dest in enumerate(sorted(d for d in out.glob('*') if d.is_dir() and (d/'model.pt').exists())):
        if index%a.shards!=a.shard:continue
        if not dest.is_dir() or not (dest/'model.pt').exists():continue
        if a.only and dest.name!=a.only:continue
        evaluate(c,dest)
