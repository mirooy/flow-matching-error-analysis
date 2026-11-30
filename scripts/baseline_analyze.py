"""Seed-level tables, clustered diagnostics and publication-oriented figures."""
import argparse,csv,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
r=Path(__file__).resolve().parents[1];c=json.loads(Path(a.config).read_text());out=r/c['output'];fig=r/'runs/figures/baseline'/out.name;fig.mkdir(parents=True,exist_ok=True);report=r/'runs/reports/baseline';report.mkdir(parents=True,exist_ok=True)
def read(path):return list(csv.DictReader(path.open()))
def write(path,rows):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(vals):return float(np.mean(vals)),float(np.std(vals,ddof=1)) if len(vals)>1 else 0.
def fmt(vals):
 m,s=stats(vals);return f'{m:.4g} ± {s:.3g}'
models=sorted(d for d in out.iterdir() if d.is_dir() and (d/'evaluation.json').exists())
assert len(models)==len(c['datasets'])*len(c['seeds'])*2,'Missing evaluated models'
summaries=[json.loads((d/'evaluation.json').read_text()) for d in models]
assert all(s['reference_converged'] for s in summaries),'Unconverged reference; inspect before reporting'
solver=[];geometry=[];variance=[]
for d in models:
 solver+=read(d/'solver_metrics.csv');geometry+=read(d/'geometry.csv');variance+=read(d/'variance_metrics.csv')
# Exact empirical W2 triangle inequality is an independent evaluation consistency check.
violations=[x for x in solver if abs(float(x['w2'])-float(x['reference_w2']))>float(x['endpoint_rmse'])+1e-8]
assert not violations,'Empirical error bound violated'
write(out/'all_solver_metrics.csv',solver);write(out/'all_geometry.csv',geometry);write(out/'all_variance_metrics.csv',variance)
groups=defaultdict(list)
for x in solver:groups[(x['dataset'],x['method'],x['solver'],int(x['nfe']))].append(x)
agg=[]
for key,rows in sorted(groups.items()):
 result=dict(zip(['dataset','method','solver','nfe'],key));result['seeds']=len(rows)
 for metric in ['endpoint_rmse','sw2','w2','w2_squared','delta_sw2_from_reference','solver_seconds']:
  mean,sd=stats([float(x[metric]) for x in rows]);result[metric+'_mean']=mean;result[metric+'_sd']=sd
 agg.append(result)
write(out/'seed_aggregates.csv',agg)
summaryrows=[]
for name in c['datasets']:
 for method in ['independent','ot']:
  rows=[x for x in summaries if x['dataset']==name and x['method']==method]
  row={'dataset':name,'method':method,'seeds':len(rows)}
  for metric in ['reference_sw2','reference_w2','reference_w2_squared','npe_empirical','transport_cost_last500','training_seconds','coupling_seconds']:
   m,s=stats([x[metric] for x in rows]);row[metric+'_mean']=m;row[metric+'_sd']=s
  for metric in ['geometric_excess','acceleration_squared','acceleration_l1','curvature_integral','velocity_variation','path_energy']:
   m,s=stats([x['geometry_means'][metric] for x in rows]);row[metric+'_mean']=m;row[metric+'_sd']=s
  summaryrows.append(row)
write(out/'model_seed_aggregates.csv',summaryrows)
# Paired comparisons, using models (not trajectories) as replicates.
paired=[]
for name in c['datasets']:
 for seed in c['seeds']:
  i=next(x for x in summaries if x['dataset']==name and x['seed']==seed and x['method']=='independent')
  o=next(x for x in summaries if x['dataset']==name and x['seed']==seed and x['method']=='ot')
  paired.append({'dataset':name,'seed':seed,'ot_minus_i_transport':o['transport_cost_last500']-i['transport_cost_last500'],'ot_minus_i_acceleration':o['geometry_means']['acceleration_squared']-i['geometry_means']['acceleration_squared'],'ot_minus_i_reference_sw2':o['reference_sw2']-i['reference_sw2'],'ot_minus_i_reference_w2':o['reference_w2']-i['reference_w2'],'training_time_ratio_ot_over_i':o['training_seconds']/i['training_seconds']})
write(out/'paired_differences.csv',paired)
# Within-run geometry correlations. No p-values: trajectories are not training seeds.
features=['geometric_excess','acceleration_l1','acceleration_squared','velocity_variation','curvature_integral']
corr=[]
for d in models:
 rows=read(d/'geometry.csv')
 for nfe in [8,32]:
  y=np.array([float(x[f'euler_{nfe}']) for x in rows])
  for feature in features:
   x=np.array([float(v[feature]) for v in rows]);rho=float(spearmanr(x,y).statistic)
   corr.append({'run':d.name,'dataset':rows[0]['dataset'],'method':rows[0]['method'],'seed':rows[0]['seed'],'nfe':nfe,'feature':feature,'spearman_rho':rho})
write(out/'within_run_correlations.csv',corr)
# Leave one MODEL RUN out, fitted on trajectories of other runs. Descriptive only.
predict=[]
for nfe in [8,32]:
 for feature in features[:3]:
  for held in models:
   trainrows=[row for d in models if d!=held for row in read(d/'geometry.csv')]
   testrows=read(held/'geometry.csv')
   def arr(rows):
    xx=np.log(np.maximum([float(v[feature]) for v in rows],1e-10));yy=np.log(np.maximum([float(v[f'euler_{nfe}']) for v in rows],1e-10));return xx,yy
   x,y=arr(trainrows);xt,yt=arr(testrows)
   weights=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
   error=np.mean((weights[0]+weights[1]*xt-yt)**2)
   predict.append({'held_run':held.name,'nfe':nfe,'feature':feature,'log_error_rmse':float(np.sqrt(error))})
write(out/'leave_one_run_out_prediction.csv',predict)
# Failure cases: within same field+solver, lower numerical error, worse target fit.
failures=[]
for d in models:
 rows=read(d/'solver_metrics.csv')
 for sol in ['euler','heun']:
  rr=sorted([x for x in rows if x['solver']==sol],key=lambda x:int(x['nfe']))
  for lo,hi in zip(rr,rr[1:]):
   if float(hi['endpoint_rmse'])<float(lo['endpoint_rmse']) and float(hi['sw2'])>float(lo['sw2']):
    failures.append({'run':d.name,'solver':sol,'nfe_from':lo['nfe'],'nfe_to':hi['nfe'],'rmse_from':lo['endpoint_rmse'],'rmse_to':hi['endpoint_rmse'],'sw2_from':lo['sw2'],'sw2_to':hi['sw2'],'sw2_increase':float(hi['sw2'])-float(lo['sw2'])})
if failures:write(out/'failure_cases.csv',failures)
else:(out/'failure_cases.json').write_text('[]')
warp=read(out/'timewarp.csv')
# Scientific figures, seed bands (SD, not confidence intervals).
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors={'independent':'#377eb8','ot':'#e66101'}
for metric,ylabel,filename,logy in [('endpoint_rmse','Numerical endpoint RMSE','numerical_error_nfe',True),('sw2','Empirical SW2 to held-out target','generation_quality_nfe',False)]:
 f,ax=plt.subplots(1,2,figsize=(10,3.8))
 for axis,name in zip(ax,c['datasets']):
  for method in ['independent','ot']:
   for sol,style in [('euler','-'),('heun','--')]:
    rr=[x for x in agg if x['dataset']==name and x['method']==method and x['solver']==sol]
    xx=np.array([x['nfe'] for x in rr]);yy=np.array([x[metric+'_mean'] for x in rr]);sd=np.array([x[metric+'_sd'] for x in rr])
    axis.plot(xx,yy,style,marker='o',ms=3,color=colors[method],label=f'{method} {sol}')
    axis.fill_between(xx,np.maximum(yy-sd,1e-12),yy+sd,color=colors[method],alpha=.12)
   if metric=='sw2':
    val=np.mean([s['reference_sw2'] for s in summaries if s['dataset']==name and s['method']==method]);axis.axhline(val,color=colors[method],ls=':',alpha=.8)
  axis.set_xscale('log',base=2)
  if logy:axis.set_yscale('log')
  axis.set(xlabel='NFE',ylabel=ylabel,title=name)
  axis.legend(fontsize=7)
 f.tight_layout();f.savefig(fig/(filename+'.png'),dpi=200);f.savefig(fig/(filename+'.pdf'));plt.close(f)
f,axes=plt.subplots(2,2,figsize=(9,8))
for i,name in enumerate(c['datasets']):
 for j,method in enumerate(['independent','ot']):
  d=out/f'{name}_42_{method}';g=np.load(d/'geometry.npz');inputs=np.load(out/'shared'/f'{name}_evaluation_inputs.npz');axis=axes[i,j]
  axis.scatter(*inputs['target'].T,s=4,c='gray',alpha=.2)
  for k in range(min(24,g['paths'].shape[1])):axis.plot(g['paths'][:,k,0],g['paths'][:,k,1],lw=.9,alpha=.7,color=colors[method])
  axis.scatter(*g['paths'][0,:24].T,s=8,c='black');axis.set(title=f'{name} / {method} / seed42',xlabel='x1',ylabel='x2');axis.set_aspect('equal',adjustable='box')
f.tight_layout();f.savefig(fig/'trajectories.png',dpi=200);f.savefig(fig/'trajectories.pdf');plt.close(f)
f,axes=plt.subplots(1,2,figsize=(10,4))
for axis,feature,label in zip(axes,['geometric_excess','acceleration_l1'],['Geometric excess length','Integrated acceleration norm']):
 for method in ['independent','ot']:
  rr=[x for x in geometry if x['method']==method]
  xx=np.maximum([float(x[feature]) for x in rr],1e-8);yy=[float(x['euler_8']) for x in rr]
  axis.scatter(xx,yy,s=7,alpha=.3,color=colors[method],label=method)
 axis.set_xscale('log');axis.set_yscale('log');axis.set(xlabel=label,ylabel='Per-trajectory Euler NFE8 error');axis.legend()
f.suptitle('Pooled view only; within-run and held-run analyses reported separately',fontsize=10);f.tight_layout();f.savefig(fig/'geometry_error.png',dpi=200);f.savefig(fig/'geometry_error.pdf');plt.close(f)
f,ax=plt.subplots(1,2,figsize=(10,4))
for axis,name in zip(ax,c['datasets']):
 for method in ['independent','ot']:
  rr=[x for x in warp if x['dataset']==name and x['method']==method and x['solver']=='euler']
  for key,style,label in [('baseline_rmse','-','original clock'),('warped_rmse','--','changed clock')]:
   xx=sorted(set(int(x['nfe']) for x in rr));yy=[np.mean([float(x[key]) for x in rr if int(x['nfe'])==n]) for n in xx]
   axis.loglog(xx,yy,style,color=colors[method],label=f'{method}: {label}')
 axis.set(title=name,xlabel='NFE',ylabel='Numerical endpoint RMSE');axis.legend(fontsize=7)
f.suptitle('Time change preserves exact geometric paths and endpoint distribution',fontsize=10);f.tight_layout();f.savefig(fig/'time_change.png',dpi=200);f.savefig(fig/'time_change.pdf');plt.close(f)
# Compact machine-readable conclusions consumed by the human-facing report.
results={'models':len(models),'all_reference_converged':True,'empirical_w2_bound_violations':len(violations),
 'training_seconds_total':sum(s['training_seconds'] for s in summaries),'gpu_hours':0,
 'failure_case_count':len(failures),'substantial_failure_count_sw2_increase_gt_0_01':sum(float(x['sw2_increase'])>.01 for x in failures),
 'lower_transport_higher_acceleration_pairs':sum(x['ot_minus_i_transport']<0 and x['ot_minus_i_acceleration']>0 for x in paired),
 'curvature_quadrature_unstable_models':sum(s['geometry_quadrature_relative_change']['curvature_integral']>.05 for s in summaries),
 'max_acceleration_quadrature_relative_change':max(s['geometry_quadrature_relative_change']['acceleration_squared'] for s in summaries),
 'prediction_summary':{},'within_run_correlation_summary':{}}
for nfe in [8,32]:
 for feature in features[:3]:
  key=f'{feature}_nfe{nfe}'
  results['prediction_summary'][key]=dict(zip(['mean','sd'],stats([x['log_error_rmse'] for x in predict if x['feature']==feature and x['nfe']==nfe])))
 for feature in features:
  results['within_run_correlation_summary'][f'{feature}_nfe{nfe}']=dict(zip(['mean','sd'],stats([x['spearman_rho'] for x in corr if x['feature']==feature and x['nfe']==nfe])))
(out/'analysis_summary.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
