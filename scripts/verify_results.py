"""Recompute archived medical contrasts and clustered means without training or arrays."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(p):return list(csv.DictReader(p.open()))
def num(r,k):return float(r[k])
def main():
 b=ROOT/'results/medical';rows=read(b/'raw_metrics.csv');assert len(rows)==648
 frozen=json.loads((b/'frozen_protocol.json').read_text());counts={'pixel':0,'feature':0};maxres=0
 index={(num(r,'seed'),num(r,'step'),num(r,'split'),r['solver'],r['space'],num(r,'nfe')):r for r in rows}
 assert len(index)==648
 for r in rows:
  residual=num(r,'total_error_squared')-sum(num(r,k) for k in ['model_error_squared','numerical_distribution_squared','cross_term']);maxres=max(maxres,abs(residual))
  assert abs(residual)<1e-12
  assert np.isclose(num(r,'sw2')**2,num(r,'total_error_squared'),rtol=1e-12,atol=1e-14)
 for c in read(b/'contrasts.csv'):
  key=(num(c,'seed'),num(c,'step'),num(c,'split'),c['solver'],c['space'])
  lo=index[key+(num(c,'from_nfe'),)];hi=index[key+(num(c,'to_nfe'),)]
  threshold=max(.05*num(lo,'sw2'),frozen['absolute_floors'][c['space']])
  meaningful=int(num(hi,'endpoint_rmse_l2')-num(lo,'endpoint_rmse_l2') < -1e-6 and num(hi,'sw2')-num(lo,'sw2')>threshold)
  assert meaningful==int(c['meaningful']);counts[c['space']]+=meaningful
  for col,keyfield in [('delta_sw2','sw2'),('delta_D','numerical_distribution_squared'),('delta_C','cross_term')]:
   assert np.isclose(num(c,col),num(hi,keyfield)-num(lo,keyfield),rtol=1e-12,atol=1e-14)
  if meaningful:assert num(c,'step')==15000
 for a in read(b/'aggregates.csv'):
  rs=[r for r in rows if r['solver']==a['solver'] and r['space']==a['space'] and num(r,'step')==num(a,'step') and num(r,'nfe')==num(a,'nfe')]
  matrix=np.array([[num(next(r for r in rs if num(r,'seed')==seed and num(r,'split')==split),a['metric']) for split in [0,1,2]] for seed in [42,43,44]])
  for key,v in [('mean',matrix.mean()),('seed_mean_sd',matrix.mean(1).std(ddof=1)),('within_seed_eval_sd',matrix.std(axis=1,ddof=1).mean())]:assert np.isclose(num(a,key),v,rtol=1e-10,atol=1e-12)
 assert counts=={'pixel':5,'feature':7}
 # Independent baseline aggregation check against the compact seed-level solver records.
 raw=read(ROOT/'results/baseline/core/all_solver_metrics.csv')
 for a in read(ROOT/'results/baseline/seed_aggregates.csv'):
  rs=[r for r in raw if r['dataset']==a['dataset'] and r['method']==a['method'] and r['solver']==a['solver'] and num(r,'nfe')==num(a,'nfe')]
  assert len(rs)==3
  for metric in ['endpoint_rmse','sw2','w2']:
   x=[num(r,metric) for r in rs]
   assert np.isclose(num(a,metric+'_mean'),np.mean(x),rtol=1e-10)
   assert np.isclose(num(a,metric+'_sd'),np.std(x,ddof=1),rtol=1e-10)
 report={'medical_rows':len(rows),'qualifying_contrasts':counts,'max_identity_residual':maxres,'medical_clustered_aggregates':'pass','baseline_seed_aggregates':'pass'}
 out=ROOT/'runs/verification';out.mkdir(parents=True,exist_ok=True);(out/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
