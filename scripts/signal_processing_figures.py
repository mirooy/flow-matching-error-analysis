"""Compact Signal Processing figures from recorded results; no training."""
import csv,json,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]
a=argparse.ArgumentParser();a.add_argument('--output',type=Path,default=P/'runs/figures/signal_processing');args=a.parse_args();O=args.output;O.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.titlesize':9,'legend.fontsize':7.2,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
C=['#0072B2','#D55E00','#009E73','#CC79A7']
def read(n):return list(csv.DictReader((P/'results'/n).open()))
def save(f,n):
 f.savefig(O/(n+'.pdf'),bbox_inches='tight');f.savefig(O/(n+'.png'),dpi=180,bbox_inches='tight');plt.close(f)
n=np.array([1,2,4,8,16,32,64]);f,axs=plt.subplots(1,3,figsize=(7,1.95),layout='constrained')
axs[0].plot(n,1/n,'o-',ms=3,label='Euler numerical RMSE');axs[0].plot(n,1-1/n,'s-',ms=3,label='Euler target $W_2$');axs[0].set(xscale='log',xlabel='Euler NFE',ylabel='Distance',title='(a) Gaussian counterexample');axs[0].legend()
axs[1].plot(1/n,1-1/n,'o-',ms=3);axs[1].scatter([0],[1],marker='s',c=C[1],label='Heun / exact flow');axs[1].set(xlabel='Numerical RMSE',ylabel='Target $W_2$',title='(b) Better integration ≠ fit');axs[1].legend()
r=read('signal_processing/solver_errors.csv')
for sol,c in zip(['euler','heun'],C):
 rr=[x for x in r if x['case']=='exponential' and x['method']==sol]
 axs[2].loglog([int(x['nfe']) for x in rr],[float(x['endpoint_error']) for x in rr],'o-',ms=3,c=c,label=sol.title())
axs[2].set(xlabel='NFE',ylabel='Endpoint error',title='(c) $\dot x=x$: convergence');axs[2].legend();save(f,'figure1')
r=read('baseline/seed_aggregates.csv');f,axs=plt.subplots(2,2,figsize=(7,3.45),layout='constrained')
handles=[]
for i,(data,title) in enumerate([('gmm','GMM'),('moons','Two Moons')]):
 for m,c,label in [('independent',C[0],'Independent'),('ot',C[1],'Minibatch OT')]:
  for sol,ls in [('euler','-'),('heun','--')]:
   rr=sorted([x for x in r if x['dataset']==data and x['method']==m and x['solver']==sol],key=lambda x:int(x['nfe']))
   for j,metric in enumerate(['endpoint_rmse','sw2']):
    axs[i,j].errorbar([int(x['nfe']) for x in rr],[float(x[metric+'_mean']) for x in rr],yerr=[float(x[metric+'_sd']) for x in rr],fmt='o'+ls,c=c,ms=2.5,capsize=2,label=f'{label} / {sol.title()}')
 for j in range(2):axs[i,j].set(xscale='log',yscale='log',xlabel='NFE',ylabel=['Endpoint RMSE','Target $SW_{2,K}$'][j],title=f'{title}: '+['numerical error','distributional fit'][j])
h,l=axs[0,0].get_legend_handles_labels();f.legend(h,l,loc='outside upper center',ncol=2,frameon=False);save(f,'figure2')
r=read('regularization/seed_aggregates.csv');m=read('regularization/model_aggregates.csv');q=read('regularization/baseline_quantile_cancellation.csv')
f,axs=plt.subplots(1,4,figsize=(7,2.05),layout='constrained')
for method,c,label in [('independent',C[0],'Independent'),('ot',C[1],'Minibatch OT')]:
 rr=sorted([x for x in m if x['split']=='validation' and x['dataset']=='moons' and x['method']==method],key=lambda x:float(x['lam']))
 axs[0].errorbar(range(5),[float(x['acceleration_squared_mean']) for x in rr],yerr=[float(x['acceleration_squared_sd']) for x in rr],fmt='o-',ms=3,c=c,capsize=2,label=label)
 rr=sorted([x for x in r if x['split']=='validation' and x['dataset']=='moons' and x['method']==method and x['solver']=='euler' and float(x['nfe'])==8],key=lambda x:float(x['lam']))
 for j,key in [(1,'rmse'),(2,'reference_sw2')]:axs[j].errorbar(range(5),[float(x[key+'_mean']) for x in rr],yerr=[float(x[key+'_sd']) for x in rr],fmt='o-',ms=3,c=c,capsize=2)
 axs[2].errorbar(range(5),[float(x['sw2_mean']) for x in rr],yerr=[float(x['sw2_sd']) for x in rr],fmt='s--',ms=2.5,c=c,capsize=2,alpha=.8)
for j in range(3):axs[j].set(xticks=range(5),xticklabels=['0','.001','.01','.1','1'],xlabel='$\lambda$ (Two Moons)',ylabel=['Mean $\int\|a\|^2dt$','Euler-8 RMSE','Target $SW_{2,K}$'][j],title=['(a) Acceleration','(b) Numerical error','(c) Ref. / Euler-8 fit'][j]);axs[j].tick_params(axis='x',labelsize=7)
axs[0].set_yscale('log');axs[1].set_yscale('log');axs[0].legend(fontsize=6.5)
for j,n in enumerate([8,16]):
 x=next(x for x in q if x['model']=='gmm_43_independent' and x['solver']==f'heun_{n}')
 vals=[float(x['reference_sw2'])**2,float(x['sw_discretization_squared']),float(x['cross_term']),float(x['low_sw2'])**2]
 axs[3].bar(np.arange(4)+(j-.5)*.32,vals,width=.3,color=C[j],label=f'Heun {n}')
axs[3].axhline(0,c='gray',lw=.5);axs[3].set(xticks=range(4),xticklabels=['M','D','C','T'],ylabel='Squared projected distance',title='(d) GMM cancellation');axs[3].legend(fontsize=6.5);save(f,'figure3')
print(O)
