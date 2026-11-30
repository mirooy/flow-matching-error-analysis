"""Remove displacement scale from held-condition predictive comparison."""
import argparse,csv,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=json.loads(Path(a.config).read_text());out=Path(__file__).resolve().parents[1]/c['output']
raw=list(csv.DictReader((out/'all_geometry.csv').open()));rows=[x for x in raw if float(x['displacement_squared'])>=1e-6];results=[]
for nfe in [8,32]:
 for feature in ['geometric_excess','acceleration_l1','acceleration_squared']:
  for ds in c['datasets']:
   for method in ['independent','ot']:
    train=[x for x in rows if (x['dataset'],x['method'])!=(ds,method)];test=[x for x in rows if (x['dataset'],x['method'])==(ds,method)]
    def arrays(rr):
     disp=np.sqrt([float(x['displacement_squared']) for x in rr]);xx=np.array([float(x[feature]) for x in rr]);yy=np.array([float(x[f'euler_{nfe}']) for x in rr])/disp
     if feature=='acceleration_l1':xx=xx/disp
     elif feature=='acceleration_squared':xx=xx/disp**2
     return np.log(np.maximum(xx,1e-10)),np.log(np.maximum(yy,1e-10))
    x,y=arrays(train);xt,yt=arrays(test);coef=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
    results.append({'held_dataset':ds,'held_method':method,'nfe':nfe,'feature':feature,'dimensionless_log_rmse':float(np.sqrt(np.mean((coef[0]+coef[1]*xt-yt)**2))),'excluded_near_zero_displacement':len(raw)-len(rows)})
with (out/'scale_normalized_condition_prediction.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
for nfe in [8,32]:
 for feature in ['geometric_excess','acceleration_l1','acceleration_squared']:
  vals=[x['dimensionless_log_rmse'] for x in results if x['nfe']==nfe and x['feature']==feature]
  print(nfe,feature,np.mean(vals),np.std(vals,ddof=1))
