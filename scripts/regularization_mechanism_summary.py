"""Descriptive mechanism summaries; no trajectory pooling for significance."""
import csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'runs/regularization'
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rows=[]
for p in sorted(base.glob('*/*/geometry.npz')):
 a=np.load(p);s=json.loads(p.with_name('summary.json').read_text());g=read(p.with_name('geometry.csv'));t=a['times'];a2=(a['accelerations']**2).sum(2).mean(1);total=np.trapz(a2,t)
 rec={k:s[k] for k in ['split','dataset','seed','method','lam']};rec.update(acceleration_peak_time=float(t[np.argmax(a2)]),early_quarter_acceleration_fraction=float(np.trapz(a2[:33],t[:33])/max(total,1e-15)),late_quarter_acceleration_fraction=float(np.trapz(a2[-33:],t[-33:])/max(total,1e-15)),mean_log_norm_integral=float(np.trapz(a['lognorm'],t,axis=0).mean()),max_log_norm=float(a['lognorm'].max()))
 for steps in [8,32]:
  for metric in ['amplification','cancellation','closure']:
   ar=np.array([float(r[metric+str(steps)]) for r in g]);rec[metric+str(steps)+'_median']=float(np.median(ar));rec[metric+str(steps)+'_p90']=float(np.quantile(ar,.9))
  predicted=np.array([float(r['predicted'+str(steps)]) for r in g]);actual=np.array([float(r['euler'+str(steps)+'_error']) for r in g]);rec['predicted_actual_rho'+str(steps)]=float(spearmanr(predicted,actual).statistic)
 rows.append(rec)
write(base/'mechanism_time_stability.csv',rows)
# Keep selection outcomes separate from fixed primary comparisons.
selection=json.loads((base/'selection.json').read_text());metrics=read(base/'all_solver_metrics.csv');out=[]
for key,sel in selection.items():
 d,m=key.split('_');l=sel['selected_lambda']
 for seed in [42,43,44]:
  def get(lam):return next(r for r in metrics if r['split']=='test' and r['dataset']==d and r['method']==m and float(r['lam'])==lam and int(float(r['seed']))==seed and r['solver']=='euler' and int(float(r['nfe']))==8)
  b=get(0);s=get(l)
  out.append(dict(dataset=d,method=m,seed=seed,selected_lambda=l,delta_rmse=float(s['rmse'])-float(b['rmse']),delta_reference_sw2=float(s['reference_sw2'])-float(b['reference_sw2']),delta_low_sw2=float(s['sw2'])-float(b['sw2'])))
write(base/'selected_test_paired.csv',out)
print('Mechanistic summaries:',len(rows),'Selected test comparisons:',len(out))
eff=[];ag=read(base/'seed_aggregates.csv')
for d in ['gmm','moons']:
 for m in ['independent','ot']:
  for l in [0,.001,.01,.1,1]:
   candidates=[r for r in ag if r['split']=='validation' and r['dataset']==d and r['method']==m and float(r['lam'])==l and float(r['rmse_mean'])<=.05]
   best=min(candidates,key=lambda r:float(r['sampling_seconds_mean'])) if candidates else None
   eff.append(dict(dataset=d,method=m,lam=l,attained=bool(best),solver=best['solver'] if best else '',nfe=best['nfe'] if best else '',sampling_seconds=best['sampling_seconds_mean'] if best else '',rmse=best['rmse_mean'] if best else '',low_sw2=best['sw2_mean'] if best else '',reference_sw2=best['reference_sw2_mean'] if best else ''))
write(base/'sampling_efficiency_threshold.csv',eff)
