"""Within-model diagnostics and exact analytic counterexample."""
import sys,csv,itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'runs/regularization';fig=ROOT/'runs/figures/regularization'
f,axes=plt.subplots(1,2,figsize=(10,4));n=np.array([1,2,4,8,16,32,64])
axes[0].plot(n,1/n,'o-',label='Endpoint RMSE');axes[0].plot(n,1-1/n,'s-',label='Target W2');axes[0].set(xscale='log',xlabel='Euler NFE',ylabel='Distance',title='Analytic translation example (c=1,k=2)');axes[0].legend()
axes[1].plot(n,(1/n)**2,'o-',label='Squared discretization term');axes[1].plot(n,-2/n,'s-',label='Signed cross term');axes[1].axhline(1,color='grey',label='Reference squared target error');axes[1].set(xscale='log',xlabel='Euler NFE',title='Exact quantile-space decomposition');axes[1].legend(fontsize=8)
f.tight_layout();f.savefig(fig/'analytic_counterexample.png',dpi=170);plt.close(f)
f,axes=plt.subplots(2,2,figsize=(10,8))
for ax,(d,m) in zip(axes.ravel(),itertools.product(['gmm','moons'],['independent','ot'])):
 for l,color in [(0,'tab:blue'),(.01,'tab:red')]:
  with (base/f'{d}_43_{m}_{l:g}'/'test/geometry.csv').open() as stream:rs=list(csv.DictReader(stream))
  ax.scatter([float(r['acceleration_squared']) for r in rs],[float(r['euler8_error']) for r in rs],label=f'λ={l}',alpha=.6,color=color)
 ax.set(title=d+' '+m+' | test seed43',xlabel='Trajectory integral ||a||²',ylabel='Per-trajectory Euler8 endpoint error');ax.legend();ax.grid(alpha=.2)
f.tight_layout();f.savefig(fig/'within_models.png',dpi=170);plt.close(f)
f,axes=plt.subplots(2,2,figsize=(11,7))
for ax,(d,m) in zip(axes.ravel(),itertools.product(['gmm','moons'],['independent','ot'])):
 for l in [0,.01,1]:
  a=np.load(base/f'{d}_43_{m}_{l:g}'/'validation/geometry.npz');ax.plot(a['times'],a['lognorm'].mean(1),label=f'λ={l}')
 ax.set(title=d+' '+m+' | validation seed43',xlabel='t',ylabel='Mean max eig((J+Jᵀ)/2)');ax.legend();ax.grid(alpha=.2)
f.tight_layout();f.savefig(fig/'local_stability_time.png',dpi=170);plt.close(f)
with (base/'seed_aggregates.csv').open() as stream:metrics=list(csv.DictReader(stream))
with (base/'model_aggregates.csv').open() as stream:models=list(csv.DictReader(stream))
f,axes=plt.subplots(2,3,figsize=(13,7))
for i,d in enumerate(['gmm','moons']):
 for j,(key,label) in enumerate([('rmse','Euler8 RMSE'),('reference_sw2','Reference SW2'),('acceleration_squared','Trajectory integral ||a||²')]):
  ax=axes[i,j]
  for m,color in [('independent','tab:blue'),('ot','tab:orange')]:
   source=models if j==2 else metrics
   rr=[r for r in source if r['split']=='validation' and r['dataset']==d and r['method']==m and (j==2 or (r['solver']=='euler' and float(r['nfe'])==8))];rr=sorted(rr,key=lambda r:float(r['lam']))
   ax.errorbar([float(r['lam']) for r in rr],[float(r[key+'_mean']) for r in rr],yerr=[float(r[key+'_sd']) for r in rr],marker='o',label=m,color=color,capsize=3)
  ax.set(xscale='symlog',xlabel='λ (linear near zero, logarithmic above .001)',ylabel=label,title=d+' | validation');ax.set_xscale('symlog',linthresh=.001);ax.legend(fontsize=8);ax.grid(alpha=.2)
  if j in [0,2]:ax.set_yscale('log')
f.suptitle('Strength ablation: mean ± SD over 3 training seeds');f.tight_layout();f.savefig(fig/'strength_ablation.png',dpi=170);f.savefig(fig/'strength_ablation.pdf');plt.close(f)
