"""Descriptive follow-through; no selection or hypothesis tests."""
import json
import numpy as np
from scipy.stats import spearmanr
from robustness_common import ROOT,BASE,read_csv,save_csv
from robustness_analyze import group,summarize
R=read_csv(BASE/'raw_metrics.csv');M=read_csv(BASE/'primary_mismatch_clusters.csv');G=read_csv(BASE/'raw_geometry.csv');F=read_csv(BASE/'analytic_field_error.csv')
# Repeat persistence: one trained-model/solver counted once; 3 shared split indicators.
persist=[]
keys=['dataset','method','lam','seed','solver']
for key,rs in group([r for r in M if r['family']=='robustness'],keys).items():
 persist.append(dict(zip(keys,key),splits=len(rs),meaningful_splits=sum(r['meaningful'] for r in rs),delta_sw2_mean=np.mean([r['delta_sw2'] for r in rs]),delta_sw2_min=min(r['delta_sw2'] for r in rs),delta_sw2_max=max(r['delta_sw2'] for r in rs),w2_worse_splits=sum(r['w2_delta']>0 for r in rs),mmd_worse_splits=sum(r['mmd2_delta']>0 for r in rs)))
save_csv(BASE/'mismatch_split_persistence.csv',persist)
# Does the *same* low-NFE field beat its reference? Require C<-D, not just negative C.
can=[]
for r in R:
 if r['nfe']!=8:continue
 can.append({**{k:r[k] for k in ['id','family','dataset','method','lam','seed','split','steps','solver']},'negative_cross':int(r['cross_term']<0),'reference_beaten':int(r['cross_term']<-r['numerical_distribution_squared']),'reference_minus_low_sw2':r['reference_sw2']-r['sw2'],'alignment':r['alignment']})
save_csv(BASE/'reference_cancellation.csv',can)
# Keep conditional variance separate; mean across 5 uniform query times is a quadrature/query statistic.
favg=summarize(F,['dataset','seed','method','lam','steps'],['approximation_error','conditional_variance','expected_cfm_sum']);joined=[]
for f in favg:
 r=next(r for r in R if r['family']=='budget' and r['dataset']==f['dataset'] and r['method']==f['method'] and r['lam']==f['lam'] and r['seed']==f['seed'] and r['steps']==f['steps'] and r['solver']=='euler' and r['nfe']==8)
 m=next(q for q in M if q['id']==r['id'] and q['solver']=='euler')
 joined.append(dict(**f,reference_sw2=r['reference_sw2'],rmse8=r['rmse'],sw2_8=r['sw2'],cross8=r['cross_term'],refinement_delta_sw2=m['delta_sw2'],meaningful=m['meaningful']))
save_csv(BASE/'field_error_budget_join.csv',joined)
# Additional post-hoc scalar diagnostics, separated by model.
extra=[]
for (ident,),rs in group(G,['id']).items():
 for p in ['lognorm_integral','acceleration_time_centroid','defect_time_centroid_8','amplification_8','cancellation_8','local_defect_sum_8']:
  rho=float(spearmanr([r[p] for r in rs],[r['error_8'] for r in rs]).statistic)
  extra.append(dict(id=ident,family=rs[0]['family'],dataset=rs[0]['dataset'],method=rs[0]['method'],lam=rs[0]['lam'],seed=rs[0]['seed'],predictor=p,rho=rho))
save_csv(BASE/'additional_within_diagnostics.csv',extra)
# Record coarse/fine quadrature caveats per model.
J=json.loads((ROOT/'configs/synthetic/robustness/evaluations.json').read_text());quad=[]
for j in J:
 s=json.loads((BASE/'evaluations'/j['id']/'complete.json').read_text())
 if 'quadrature_relative' in s:quad.append(dict(id=j['id'],family=j['family'],relative_change=s['quadrature_relative']))
save_csv(BASE/'geometry_quadrature_check.csv',quad)
print('Extended descriptive tables saved')
