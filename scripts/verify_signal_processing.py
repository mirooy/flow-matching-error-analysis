"""Check scientific accounting in the supplementary recorded results."""
import csv,json,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]
def read(s):return list(csv.DictReader((P/'results'/s).open()))
def main():
 rows=read('signal_processing/gap_seed_results.csv');assert len(rows)==15
 for arm in ['adapted','batch512','budget6000']:
  rr=[x for x in rows if x['arm']==arm];assert {int(x['seed']) for x in rr}==set(range(42,47))
  for x in rr:
   denom=float(x['denominator_w2_squared']);assert denom>0
   for n in [64,512]:assert abs(abs(float(x[f'path_energy{n}'])-denom)/denom-float(x[f'npe{n}']))<1e-12
   assert float(x['reference_delta'])<=1e-7 and x['reference_converged']=='True'
 summaries=json.load((P/'results/signal_processing/gap_summary.json').open())
 for s in summaries:
  rr=[x for x in rows if x['arm']==s['arm']]
  for k in ['npe64','npe512','reference_sw2','reference_w2','training_seconds']:
   v=np.array([float(x[k]) for x in rr]);assert abs(v.mean()-s[k+'_mean'])<1e-12;assert abs(v.std(ddof=1)-s[k+'_sd'])<1e-12
 a=[x for x in rows if x['arm']=='adapted' and int(x['seed'])<45]
 assert abs(np.mean([float(x['npe64']) for x in a])-.2541721638)<1e-6
 r=read('robustness/primary_mismatch_clusters.csv');assert len(r)==456
 assert sum(int(x['meaningful']) for x in r)==18
 assert sum(float(x['rmse_after'])<float(x['rmse_before']) and float(x['delta_sw2'])<0 for x in r)==335
 for x in r:assert bool(int(x['meaningful']))==((float(x['rmse_before'])-float(x['rmse_after'])>1e-6) and float(x['delta_sw2'])>.01)
 med=read('medical/contrasts.csv')
 for space,count in [('pixel',5),('feature',7)]:
  rr=[x for x in med if x['space']==space];assert len(rr)==54
  q=[x for x in rr if int(float(x['meaningful']))];assert len(q)==count
  assert {int(float(x['step'])) for x in q}=={15000}
  from collections import Counter
  clusters=Counter((int(float(x['seed'])),int(float(x['step'])),x['solver']) for x in q)
  assert [key for key,n in clusters.items() if n==3]==[(42,15000,'heun')]
 # Observed orders recomputed from existing raw exponential controls.
 rr=read('signal_processing/solver_errors.csv');orders={}
 for sol in ['euler','heun']:
  errs={int(x['steps']):float(x['endpoint_error']) for x in rr if x['case']=='exponential' and x['method']==sol}
  orders[sol]=math.log2(errs[64]/errs[128])
 assert abs(orders['euler']-.9897869109)<1e-9 and abs(orders['heun']-1.9915303484)<1e-9
 print(json.dumps({'seed_records':15,'all_references_converged':True,'synthetic_mismatches':18,'synthetic_both_improve':335,'medical_counts':[5,7],'observed_orders':orders,'status':'pass'},indent=2))
if __name__=='__main__':main()
