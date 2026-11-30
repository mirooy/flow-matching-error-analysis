import argparse,json
import numpy as np
from medical_core import ROOT,save_csv,read_csv
from robustness_analyze import group
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['smoke','full'],default='smoke');a=p.parse_args();base=ROOT/'runs/medical'/a.mode;f=json.loads((base/'frozen_protocol.json').read_text());c=f['config'];rows=[];refs=[]
for seed in c['seeds']:
 for step in c['checkpoints']:
  for split in c['eval_splits']:
   d=base/f'eval_{seed}_{step}_{split}';s=json.loads((d/'complete.json').read_text());assert s['reference']['converged'];refs.append(s);rows+=read_csv(d/'metrics.csv')
save_csv(base/'raw_metrics.csv',rows);contrasts=[]
for key,rs in group(rows,['seed','step','split','solver','space']).items():
 sol=key[3];space=key[4];n0,n1=c['primary_contrasts'][sol];lo=next(r for r in rs if r['nfe']==n0);hi=next(r for r in rs if r['nfe']==n1)
 threshold=max(c['relative_quality_threshold']*lo['sw2'],f['absolute_floors'][space]);dr=hi['endpoint_rmse_l2']-lo['endpoint_rmse_l2'];dq=hi['sw2']-lo['sw2'];dd=hi['numerical_distribution_squared']-lo['numerical_distribution_squared'];dc=hi['cross_term']-lo['cross_term']
 contrasts.append(dict(zip(['seed','step','split','solver','space'],key),from_nfe=n0,to_nfe=n1,rmse_before=lo['endpoint_rmse_l2'],rmse_after=hi['endpoint_rmse_l2'],sw2_before=lo['sw2'],sw2_after=hi['sw2'],delta_sw2=dq,threshold=threshold,meaningful=int(dr< -1e-6 and dq>threshold),delta_D=dd,delta_C=dc,cancellation_explains=int(dd<0 and dc> -dd),coarse_cross=lo['cross_term'],coarse_D=lo['numerical_distribution_squared']))
save_csv(base/'contrasts.csv',contrasts);agg=[]
for key,rs in group(rows,['step','solver','nfe','space']).items():
 for metric in ['endpoint_rmse_l2','endpoint_rmse_per_pixel','sw2','reference_sw2','sampling_seconds','model_error_squared','numerical_distribution_squared','cross_term']:
  mat=np.array([[next(r[metric] for r in rs if r['seed']==s and r['split']==k) for k in c['eval_splits']] for s in c['seeds']]);agg.append(dict(zip(['step','solver','nfe','space'],key),metric=metric,mean=mat.mean(),seed_mean_sd=mat.mean(1).std(ddof=1),within_seed_eval_sd=mat.std(axis=1,ddof=1).mean()))
save_csv(base/'aggregates.csv',agg);persist=[]
for key,rs in group(contrasts,['seed','step','solver','space']).items():persist.append(dict(zip(['seed','step','solver','space'],key),meaningful_splits=sum(r['meaningful'] for r in rs),splits=len(rs)))
save_csv(base/'persistence.csv',persist)
summary=dict(status='CPU implementation smoke ONLY; medical external validity NOT assessed' if c['smoke'] else 'Accelerator external-validation experiment',evaluations=len(refs),solver_space_rows=len(rows),all_references_converged=True,max_reference_endpoint_l2_delta=max(r['reference']['ladder'][-1]['endpoint_max'] for r in refs),max_identity_residual=max(abs(r['identity_residual']) for r in rows),contrasts=len(contrasts),meaningful_by_space={s:sum(r['meaningful'] for r in contrasts if r['space']==s) for s in ['pixel','feature']},all_three_split_cases=[r for r in persist if r['meaningful_splits']==3],absolute_floors=f['absolute_floors'],overlap=f['overlap'],compute_ledger=json.loads((base/'compute_ledger.json').read_text()))
(base/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
