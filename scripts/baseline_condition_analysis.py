"""Stricter predictive holdout: omit all three seeds of a dataset-method condition."""
import argparse,csv,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=json.loads(Path(a.config).read_text());r=Path(__file__).resolve().parents[1];out=r/c['output']
rows=list(csv.DictReader((out/'all_geometry.csv').open()));results=[]
for nfe in [8,32]:
 for feature in ['geometric_excess','acceleration_l1','acceleration_squared']:
  for ds in c['datasets']:
   for method in ['independent','ot']:
    train=[x for x in rows if (x['dataset'],x['method'])!=(ds,method)]
    test=[x for x in rows if (x['dataset'],x['method'])==(ds,method)]
    def arrays(rr):
     return np.log(np.maximum([float(x[feature]) for x in rr],1e-10)),np.log(np.maximum([float(x[f'euler_{nfe}']) for x in rr],1e-10))
    x,y=arrays(train);xt,yt=arrays(test);coef=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
    results.append({'held_dataset':ds,'held_method':method,'nfe':nfe,'feature':feature,'log_error_rmse':float(np.sqrt(np.mean((coef[0]+coef[1]*xt-yt)**2)))})
with (out/'leave_one_condition_out_prediction.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
for nfe in [8,32]:
 for feature in ['geometric_excess','acceleration_l1','acceleration_squared']:
  v=[x['log_error_rmse'] for x in results if x['nfe']==nfe and x['feature']==feature]
  print(nfe,feature,np.mean(v),np.std(v,ddof=1))
