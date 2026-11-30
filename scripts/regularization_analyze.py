import csv,json,argparse,itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];c=json.loads((ROOT/'configs/synthetic/regularization/cpu.json').read_text());base=ROOT/c['output'];fig=ROOT/'runs/figures/regularization';fig.mkdir(parents=True,exist_ok=True)
def read(p):
 with p.open() as f:rs=list(csv.DictReader(f))
 for r in rs:
  for k,v in r.items():
   try:r[k]=float(v)
   except (ValueError,TypeError):pass
 return rs
def write(p,rows):
 if not rows:return
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def collect(split):
 rows=[];models=[];within=[];geometry=[]
 for p in sorted(base.glob('*/'+split+'/summary.json')):
  s=json.loads(p.read_text());models.append(s);rows+=read(p.parent/'metrics.csv');within+=read(p.parent/'within.csv');geometry+=read(p.parent/'geometry.csv')
 return rows,models,within,geometry
def group(rows,keys):
 g=defaultdict(list)
 for r in rows:g[tuple(r[k] for k in keys)].append(r)
 return g
def means(rows,keys,metrics):
 out=[]
 for kk,rs in group(rows,keys).items():
  r=dict(zip(keys,kk));r['n']=len(rs)
  for m in metrics:
   vals=[x[m] for x in rs];r[m+'_mean']=float(np.mean(vals));r[m+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else float('nan')
  out.append(r)
 return out
p=argparse.ArgumentParser();p.add_argument('--select',action='store_true');a=p.parse_args()
vr,vm,vw,vg=collect('validation')
if a.select:
 assert len(vm)==60,'Full validation sweep required before selection'
 selection={}
 for d,m in itertools.product(c['datasets'],['independent','ot']):
  rs=[r for r in vr if r['dataset']==d and r['method']==m and r['solver']=='euler' and r['nfe']==8]
  stats=means(rs,['lam'],['reference_sw2','rmse']);b=next(r for r in stats if r['lam']==0)
  feasible=[r for r in stats if r['reference_sw2_mean']<=b['reference_sw2_mean']+.01]
  chosen=min(feasible,key=lambda r:(r['rmse_mean'],r['lam']))
  selection[d+'_'+m]=dict(selected_lambda=chosen['lam'],threshold=b['reference_sw2_mean']+.01,candidates=stats,feasible_lambdas=[r['lam'] for r in feasible])
 dest=base/'selection.json'
 if dest.exists():assert json.loads(dest.read_text())==selection
 else:dest.write_text(json.dumps(selection,indent=2))
 print(json.dumps(selection,indent=2));raise SystemExit
tr,tm,tw,tg=collect('test');rows=vr+tr;models=vm+tm
write(base/'all_solver_metrics.csv',rows);write(base/'within_model_correlations.csv',vw+tw);write(base/'all_geometry.csv',vg+tg)
agg=means(rows,['split','dataset','method','lam','solver','nfe'],['rmse','sw2','reference_sw2','w2','reference_w2','sampling_seconds','sw_discretization_squared','sw_cross_term'])
write(base/'seed_aggregates.csv',agg)
magg=means(models,['split','dataset','method','lam'],['acceleration_squared','geometric_excess','velocity_variation','training_seconds','transport','cancellation8','closure8','closure32'])
write(base/'model_aggregates.csv',magg)
# Primary paired changes and factorial interaction; no unpaired pseudo-replication.
paired=[];factorial=[]
for split,d in itertools.product(['validation','test'],c['datasets']):
 for seed in c['seeds']:
  v={}
  for m,l in itertools.product(['independent','ot'],[0,.01]):
   match=[r for r in rows if r['split']==split and r['dataset']==d and r['seed']==seed and r['method']==m and r['lam']==l and r['solver']=='euler' and r['nfe']==8]
   if match:v[(m,l)]=match[0]
  if len(v)!=4:continue
  for met in ['rmse','reference_sw2','sw2']:
   for m in ['independent','ot']:
    paired.append(dict(split=split,dataset=d,seed=seed,method=m,metric=met,delta=v[(m,.01)][met]-v[(m,0)][met]))
   factorial.append(dict(split=split,dataset=d,seed=seed,metric=met,interaction=(v[('ot',.01)][met]-v[('ot',0)][met])-(v[('independent',.01)][met]-v[('independent',0)][met])))
write(base/'primary_paired_deltas.csv',paired);write(base/'factorial_interaction.csv',factorial)
write(base/'primary_paired_aggregates.csv',means(paired,['split','dataset','method','metric'],['delta']))
write(base/'factorial_interaction_aggregates.csv',means(factorial,['split','dataset','metric'],['interaction']))
# Between model: explicitly pooled vs within dataset/coupling across seeds and strengths.
between=[]
for split in ['validation','test']:
 for d,m in [('all','all')]+[(d,m) for d in c['datasets'] for m in ['independent','ot']]:
  ss=[s for s in models if s['split']==split and (d=='all' or s['dataset']==d) and (m=='all' or s['method']==m)]
  for x,y in [('acceleration_squared','rmse'),('geometric_excess','rmse'),('transport','acceleration_squared'),('rmse','sw2'),('rmse','reference_sw2')]:
   values=[]
   for s in ss:
    r=next(r for r in rows if all(r[k]==s[k] for k in ['split','dataset','seed','method','lam']) and r['solver']=='euler' and r['nfe']==8)
    values.append((s[x] if x in s else r[x],s[y] if y in s else r[y]))
   z=np.array(values)
   if len(z)>2:between.append(dict(split=split,dataset=d,method=m,x=x,y=y,n=len(z),rho=float(spearmanr(z[:,0],z[:,1]).statistic)))
write(base/'between_model_correlations.csv',between)
# Pareto mean validation config points; costs need numerical target and quality caveat.
pareto=[]
for d in c['datasets']:
 points=[r for r in agg if r['split']=='validation' and r['dataset']==d and r['solver']=='euler' and r['nfe']==8]
 for objective,y in [('reference_quality','reference_sw2_mean'),('low_nfe_quality','sw2_mean')]:
  for r in points:
   dominated=any(q['rmse_mean']<=r['rmse_mean'] and q[y]<=r[y] and (q['rmse_mean']<r['rmse_mean'] or q[y]<r[y]) for q in points)
   pareto.append(dict(dataset=d,method=r['method'],lam=r['lam'],objective=objective,x=r['rmse_mean'],y=r[y],pareto=not dominated,attained=True))
 for r in points:
  candidates=[q for q in agg if q['split']=='validation' and q['dataset']==d and q['method']==r['method'] and q['lam']==r['lam'] and q['rmse_mean']<=.05]
  best=min(candidates,key=lambda q:q['sampling_seconds_mean']) if candidates else None
  train=next(s for s in magg if s['split']=='validation' and s['dataset']==d and s['method']==r['method'] and s['lam']==r['lam'])['training_seconds_mean']
  pareto.append(dict(dataset=d,method=r['method'],lam=r['lam'],objective='cost_at_rmse_0.05',x=train,y=best['sampling_seconds_mean'] if best else float('inf'),pareto=False,attained=best is not None))
 cost=[r for r in pareto if r['dataset']==d and r['objective']=='cost_at_rmse_0.05']
 for r in cost:r['pareto']=r['attained'] and not any(q['x']<=r['x'] and q['y']<=r['y'] and (q['x']<r['x'] or q['y']<r['y']) for q in cost)
write(base/'pareto_validation.csv',pareto)
# All solver refinement failures, not only examples.
fail=[]
for key,rs in group(rows,['split','dataset','seed','method','lam','solver']).items():
 rs=sorted(rs,key=lambda r:r['nfe'])
 for aa,bb in zip(rs[:-1],rs[1:]):
  if bb['rmse']<aa['rmse'] and bb['sw2']>aa['sw2']:
   fail.append(dict(zip(['split','dataset','seed','method','lam','solver'],key),from_nfe=aa['nfe'],to_nfe=bb['nfe'],rmse_before=aa['rmse'],rmse_after=bb['rmse'],sw2_before=aa['sw2'],sw2_after=bb['sw2'],delta_sw2=bb['sw2']-aa['sw2']))
write(base/'solver_refinement_failures.csv',fail)
# Full-loss scales: baseline every100 steps, others every step. Late phase only.
losses=[]
for pth in sorted(base.glob('*/training.json')):
 s=json.loads(pth.read_text());rr=read(pth.with_name('training.csv'))[-500:];acc=[r['acc'] for r in rr if isinstance(r['acc'],float)]
 losses.append(dict(dataset=s['dataset'],seed=s['seed'],method=s['method'],lam=s['lam'],cfm=np.mean([r['cfm'] for r in rr]),acc=np.mean(acc),weighted_ratio=s['lam']*np.mean(acc)/np.mean([r['cfm'] for r in rr]),acc_measurements=len(acc)))
write(base/'late_loss_scales.csv',losses)
# Figures: each split explicit; lambda sweep only validation.
colors={'independent':'tab:blue','ot':'tab:orange'}
for metric,title in [('rmse','Numerical endpoint RMSE'),('sw2','Low-NFE SW2')]:
 f,axes=plt.subplots(1,2,figsize=(11,4))
 for ax,d in zip(axes,c['datasets']):
  for m,l,solver in itertools.product(['independent','ot'],[0,.01],['euler','heun']):
   rs=sorted([r for r in agg if r['split']=='test' and r['dataset']==d and r['method']==m and r['lam']==l and r['solver']==solver],key=lambda r:r['nfe'])
   ax.errorbar([r['nfe'] for r in rs],[r[metric+'_mean'] for r in rs],yerr=[r[metric+'_sd'] for r in rs],label=f'{m} λ={l} {solver}',linestyle='-' if solver=='euler' else '--',marker='o' if l==0 else 's',markersize=3,alpha=.8)
  ax.set(xscale='log',xlabel='Matched NFE',ylabel=title,title=d+' | held-out test');ax.grid(alpha=.2)
  if metric=='rmse':ax.set_yscale('log')
 axes[1].legend(fontsize=6);f.tight_layout();f.savefig(fig/(metric+'_nfe.png'),dpi=170);plt.close(f)
f,axes=plt.subplots(2,3,figsize=(14,8))
for i,d in enumerate(c['datasets']):
 for j,obj in enumerate(['reference_quality','low_nfe_quality','cost_at_rmse_0.05']):
  ax=axes[i,j];rs=[r for r in pareto if r['dataset']==d and r['objective']==obj and r['attained']]
  for r in rs:
   ax.scatter(r['x'],r['y'],color=colors[r['method']],marker='*' if r['pareto'] else 'o',s=110 if r['pareto'] else 30);ax.annotate(str(r['lam']),(r['x'],r['y']),fontsize=7)
  front=sorted([r for r in rs if r['pareto']],key=lambda r:r['x']);ax.plot([r['x'] for r in front],[r['y'] for r in front],color='grey',alpha=.5)
  ax.set(title=d+' | '+obj,xlabel='Training seconds' if j==2 else 'Euler8 RMSE',ylabel='Sampling seconds at RMSE≤.05' if j==2 else ('Reference SW2' if j==0 else 'Euler8 SW2'));ax.grid(alpha=.2)
f.suptitle('Validation Pareto fronts; blue=Independent, orange=OT; star=non-dominated; labels=λ');f.tight_layout();f.savefig(fig/'pareto.png',dpi=170);plt.close(f)
f,axes=plt.subplots(2,2,figsize=(10,7))
for ax,(d,m) in zip(axes.ravel(),itertools.product(c['datasets'],['independent','ot'])):
 for l in c['lambdas']:
  arrays=[np.load(base/f'{d}_{s}_{m}_{l:g}'/'validation/geometry.npz') for s in c['seeds']]
  a=np.stack([np.mean((x['accelerations']**2).sum(2),axis=1) for x in arrays]);ax.plot(arrays[0]['times'],a.mean(0),label=str(l));ax.fill_between(arrays[0]['times'],a.mean(0)-a.std(0,ddof=1),a.mean(0)+a.std(0,ddof=1),alpha=.12)
 ax.set(title=d+' '+m,xlabel='t',ylabel='Mean ||a||²');ax.legend(title='λ',fontsize=7)
f.tight_layout();f.savefig(fig/'acceleration_time.png',dpi=170);plt.close(f)
f,axes=plt.subplots(2,2,figsize=(10,8))
for ax,(d,m) in zip(axes.ravel(),itertools.product(c['datasets'],['independent','ot'])):
 for l in [0,.01]:
  a=np.load(base/f'{d}_42_{m}_{l:g}'/'test/geometry.npz');paths=a['paths']
  for k in range(12):ax.plot(paths[:,k,0],paths[:,k,1],alpha=.6,color='tab:blue' if l==0 else 'tab:red')
 ax.set(title=d+' '+m,aspect='equal');ax.grid(alpha=.2)
f.suptitle('Test seed42: blue λ=0; red λ=.01; same 12 initial noises');f.tight_layout();f.savefig(fig/'trajectories.png',dpi=170);plt.close(f)
f,axes=plt.subplots(1,2,figsize=(11,4))
for ax,pred in zip(axes,['acceleration_squared','geometric_excess']):
 for s in vm:
  r=next(r for r in vr if all(r[k]==s[k] for k in ['dataset','seed','method','lam']) and r['solver']=='euler' and r['nfe']==8)
  ax.scatter(s[pred],r['rmse'],color=colors[s['method']],marker='o' if s['dataset']=='gmm' else '^',alpha=.6)
 ax.set(xscale='log',yscale='log',xlabel=pred,ylabel='Euler8 RMSE',title='Between models | validation')
f.tight_layout();f.savefig(fig/'between_models.png',dpi=170);plt.close(f)
summary=dict(validation_models=len(vm),test_models=len(tm),all_references_converged=all(s['reference_converged'] for s in models),maximum_reference_delta=max(s['reference_ladder'][-1]['endpoint_rmse'] for s in models),max_acceleration_quadrature_relative=max(s['acceleration_quadrature_relative'] for s in models),solver_refinement_failures=len(fail),failures_sw2_over_01=sum(r['delta_sw2']>.01 for r in fail),summed_training_seconds=sum(json.loads(p.read_text())['seconds'] for p in base.glob('*/training.json')),within_negative_acceleration=sum(r['rho']<0 for r in vw if r['predictor']=='acceleration'))
(base/'analysis_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
