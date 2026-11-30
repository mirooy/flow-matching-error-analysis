import json,itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from robustness_common import ROOT,BASE,read_csv,save_csv
C=json.loads((ROOT/'configs/synthetic/robustness/protocol.json').read_text());J=json.loads((ROOT/'configs/synthetic/robustness/evaluations.json').read_text())
def group(rows,keys):
 out=defaultdict(list)
 for r in rows:out[tuple(r[k] for k in keys)].append(r)
 return out

def summarize(rows,keys,fields):
 out=[]
 for key,rs in group(rows,keys).items():
  x=dict(zip(keys,key));x['n']=len(rs)
  for field in fields:
   v=[r[field] for r in rs if isinstance(r.get(field),(int,float)) and np.isfinite(r[field])]
   x[field+'_valid_count']=len(v);x[field+'_undefined_count']=len(rs)-len(v)
   x[field+'_mean']=float(np.mean(v)) if v else '';x[field+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else ''
  out.append(x)
 return out

def crossed(rs,metric):
 mat=np.array([[next(r[metric] for r in rs if r['seed']==seed and r['split']==split) for split in [0,1,2]] for seed in [42,43,44]])
 grand=mat.mean();row=mat.mean(1);col=mat.mean(0);res=mat-row[:,None]-col[None,:]+grand
 mse=(res*res).sum()/4;msr=3*((row-grand)**2).sum()/2;msc=3*((col-grand)**2).sum()/2
 return dict(mean=float(grand),seed_mean_sd=float(row.std(ddof=1)),within_seed_eval_sd=float(np.mean(mat.std(axis=1,ddof=1))),split_mean_sd=float(col.std(ddof=1)),seed_variance_component=max(float((msr-mse)/3),0.),split_variance_component=max(float((msc-mse)/3),0.),interaction_residual_variance=float(mse))

def main():
 rows=[];summaries=[];geometry=[];within=[];times=[]
 for j in J:
  p=BASE/'evaluations'/j['id'];assert (p/'complete.json').exists(),j['id']
  summaries.append(json.loads((p/'complete.json').read_text()));rows+=read_csv(p/'metrics.csv')
  if (p/'geometry.csv').exists():geometry+=read_csv(p/'geometry.csv');within+=read_csv(p/'within.csv');times+=read_csv(p/'defect_time.csv')
 save_csv(BASE/'raw_metrics.csv',rows);save_csv(BASE/'raw_geometry.csv',geometry);save_csv(BASE/'raw_within_correlations.csv',within);save_csv(BASE/'raw_defect_time.csv',times)
 fields=['rmse','sw2','reference_sw2','model_error_squared','numerical_distribution_squared','cross_term','alignment','sw2_512','reference_sw2_512','w2','reference_w2','mmd2','reference_mmd2','mode_mass_tv','reference_mode_mass_tv','off_mode_fraction','reference_off_mode_fraction']
 agg=summarize(rows,['family','dataset','regime','method','lam','width','batch','steps','solver','nfe'],fields);save_csv(BASE/'aggregates.csv',agg)
 # Crossed uncertainty, never interpreting 9 correlated cells as 9 optimization seeds.
 robust=[r for r in rows if r['family']=='robustness'];variance=[]
 for key,rs in group(robust,['dataset','method','lam','solver','nfe']).items():
  for field in ['rmse','sw2','reference_sw2','sw2_512','w2','reference_w2','mmd2','reference_mmd2','cross_term']:
   variance.append(dict(zip(['dataset','method','lam','solver','nfe'],key),metric=field,**crossed(rs,field)))
 save_csv(BASE/'robustness_variability.csv',variance)
 # Selected-vs-baseline deltas on every shared seed/split. No retuning.
 sel=json.loads((ROOT/'runs/regularization/selection.json').read_text());paired=[]
 for d,m,seed,split in itertools.product(['gmm','moons'],['independent','ot'],[42,43,44],[0,1,2]):
  lam=sel[d+'_'+m]['selected_lambda']
  def get(l):return next(r for r in robust if r['dataset']==d and r['method']==m and r['seed']==seed and r['split']==split and r['lam']==l and r['solver']=='euler' and r['nfe']==8)
  b=get(0);s=get(lam)
  for metric in ['rmse','reference_sw2','sw2','reference_sw2_512','reference_w2','reference_mmd2','reference_mode_mass_tv']:
   if not isinstance(b[metric],float):continue
   paired.append(dict(dataset=d,method=m,seed=seed,split=split,lam=lam,metric=metric,baseline=b[metric],selected=s[metric],delta=s[metric]-b[metric]))
 save_csv(BASE/'selected_paired_cells.csv',paired)
 seed_delta=summarize(paired,['dataset','method','lam','metric','seed'],['delta']);save_csv(BASE/'selected_paired_seed_means.csv',seed_delta)
 save_csv(BASE/'selected_paired_summary.csv',summarize(seed_delta,['dataset','method','lam','metric'],['delta_mean']))
 # Unit: trained-model/split/solver. Primary contrasts fixed; edge search secondary only.
 mismatch=[];adjacent=[]
 for key,rs in group(rows,['id','solver']).items():
  rs=sorted(rs,key=lambda r:r['nfe']);n0,n1=(8,32) if key[1]=='euler' else (8,16)
  a=next(r for r in rs if r['nfe']==n0);b=next(r for r in rs if r['nfe']==n1)
  common={k:a[k] for k in ['id','family','dataset','regime','seed','method','lam','width','batch','steps','split','solver']}
  gap=b['sw2']-a['sw2'];good=b['rmse']<a['rmse']-1e-6
  mismatch.append(dict(**common,from_nfe=n0,to_nfe=n1,rmse_before=a['rmse'],rmse_after=b['rmse'],sw2_before=a['sw2'],sw2_after=b['sw2'],reference_sw2=a['reference_sw2'],delta_sw2=gap,delta_D=b['numerical_distribution_squared']-a['numerical_distribution_squared'],delta_C=b['cross_term']-a['cross_term'],meaningful=int(good and gap>.01),relative_meaningful=int(good and gap>max(.01,.05*a['sw2'])),w2_delta=b['w2']-a['w2'],mmd2_delta=b['mmd2']-a['mmd2'],sw2_512_delta=b['sw2_512']-a['sw2_512'],mode_mass_delta=b['mode_mass_tv']-a['mode_mass_tv'] if isinstance(a['mode_mass_tv'],float) else ''))
  for a,b in zip(rs[:-1],rs[1:]):
   if b['rmse']<a['rmse']-1e-6 and b['sw2']>a['sw2']:
    adjacent.append(dict(**common,from_nfe=a['nfe'],to_nfe=b['nfe'],delta_sw2=b['sw2']-a['sw2'],meaningful=int(b['sw2']-a['sw2']>.01)))
 save_csv(BASE/'primary_mismatch_clusters.csv',mismatch);save_csv(BASE/'adjacent_mismatch_descriptive.csv',adjacent)
 save_csv(BASE/'mismatch_summary.csv',summarize(mismatch,['family','dataset','regime','method','lam','width','batch','steps','solver'],['meaningful','relative_meaningful','delta_sw2','reference_sw2','w2_delta','mmd2_delta','sw2_512_delta']))
 # Checkpoint changes: lower reference error does not mechanically force less cancellation/mismatch.
 changes=[]
 for key,rs in group([r for r in mismatch if r['family']=='budget'],['dataset','method','lam','seed','solver']).items():
  rs=sorted(rs,key=lambda r:r['steps'])
  for a,b in zip(rs[:-1],rs[1:]):changes.append(dict(zip(['dataset','method','lam','seed','solver'],key),from_steps=a['steps'],to_steps=b['steps'],delta_reference_sw2=b['reference_sw2']-a['reference_sw2'],delta_mismatch_gap=b['delta_sw2']-a['delta_sw2'],reference_improves=int(b['reference_sw2']<a['reference_sw2']),mismatch_gap_increases=int(b['delta_sw2']>a['delta_sw2'])))
 save_csv(BASE/'budget_checkpoint_changes.csv',changes)
 # Between-model correlations, explicitly stratified by experimental family and dataset/coupling.
 between=[]
 for family in ['robustness','budget','regime','capacity']:
  ss=[s for s in summaries if s['family']==family and 'acceleration_squared' in s]
  for d,m in [('all','all')]+list(itertools.product(['gmm','moons'],['independent','ot'])):
   sub=[s for s in ss if (d=='all' or s['dataset']==d) and (m=='all' or s['method']==m)]
   if len(sub)<3:continue
   for pred in ['acceleration_squared','geometric_excess','propagated_defect8']:
    xx=[];yy=[]
    for s in sub:
     r=next(r for r in rows if r['id']==s['id'] and r['solver']=='euler' and r['nfe']==8);xx.append(s[pred]);yy.append(r['rmse'])
    between.append(dict(family=family,dataset=d,method=m,predictor=pred,n=len(sub),rho=float(spearmanr(xx,yy).statistic)))
 save_csv(BASE/'between_model_correlations.csv',between)
 # Model-level geometry summaries provide full seed results, not trajectory-pooled tests.
 gm=summarize(geometry,['id','family','dataset','regime','method','seed','lam','width','batch','steps','split'],['acceleration_squared','geometric_excess','local_defect_sum_8','defect_time_centroid_8','amplification_8','cancellation_8','closure_8','closure_32','predicted_error_8','error_8']);save_csv(BASE/'model_geometry_summary.csv',gm)
 # Descriptive mean Pareto frontier on NEW evaluation data, not a new selection mechanism.
 pareto=[]
 for d in ['gmm','moons']:
  pts=[r for r in agg if r['family']=='robustness' and r['dataset']==d and r['solver']=='euler' and r['nfe']==8]
  for quality in ['reference_sw2_mean','sw2_mean']:
   for r in pts:
    dom=any(q['rmse_mean']<=r['rmse_mean'] and q[quality]<=r[quality] and (q['rmse_mean']<r['rmse_mean'] or q[quality]<r[quality]) for q in pts)
    pareto.append(dict(dataset=d,method=r['method'],lam=r['lam'],quality=quality,rmse=r['rmse_mean'],distance=r[quality],pareto=int(not dom)))
 save_csv(BASE/'robustness_pareto.csv',pareto)
 # Matched512 metric sign comparisons; tiny differences not called substantive failures.
 disagree=[]
 for r in mismatch:
  ds=r['sw2_512_delta'];dw=r['w2_delta'];dm=r['mmd2_delta']
  disagree.append(dict(id=r['id'],family=r['family'],dataset=r['dataset'],method=r['method'],lam=r['lam'],solver=r['solver'],sw2_delta=ds,w2_delta=dw,mmd2_delta=dm,sw_w2_opposite=int(ds*dw<0),sw_mmd_opposite=int(ds*dm<0),sw_w2_material_opposite=int(abs(ds)>.01 and abs(dw)>.01 and ds*dw<0)))
 save_csv(BASE/'metric_disagreement.csv',disagree)
 # Size sensitivity on nested prefixes.
 save_csv(BASE/'sample_size_sensitivity.csv',[dict(id=r['id'],dataset=r['dataset'],method=r['method'],lam=r['lam'],seed=r['seed'],split=r['split'],reference_sw2_1024=r['reference_sw2'],reference_sw2_512=r['reference_sw2_512'],delta=r['reference_sw2']-r['reference_sw2_512']) for r in robust if r['solver']=='euler' and r['nfe']==8])
 total_train=sum(json.loads(p.read_text())['training_seconds'] for p in (BASE/'training').glob('*/complete.json'))
 result=dict(training_runs=len(list((BASE/'training').glob('*/complete.json'))),evaluations=len(summaries),solver_rows=len(rows),all_references_converged=all(s['reference_converged'] for s in summaries),max_reference_delta=max(s['reference_ladder'][-1]['endpoint_rmse'] for s in summaries),max_identity_residual=max(abs(r['identity_residual']) for r in rows),max_geometry_quadrature_relative=max(s.get('quadrature_relative',0) for s in summaries),training_seconds=total_train,evaluation_job_seconds=sum(s['evaluation_seconds'] for s in summaries),primary_mismatch_clusters=sum(r['meaningful'] for r in mismatch),primary_clusters=len(mismatch),robustness_primary_mismatch_clusters=sum(r['meaningful'] for r in mismatch if r['family']=='robustness'),robustness_primary_clusters=sum(r['family']=='robustness' for r in mismatch),metric_sw_w2_material_opposite=sum(r['sw_w2_material_opposite'] for r in disagree))
 (BASE/'analysis_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
