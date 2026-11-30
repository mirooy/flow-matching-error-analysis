"""Publication figures from completed robustness CSVs; analytical panel explicitly labeled."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from robustness_common import ROOT,BASE,read_csv
from robustness_analyze import group
F=ROOT/'runs/figures/robustness';F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
colors={'independent':'#0072B2','ot':'#D55E00'}
R=read_csv(BASE/'raw_metrics.csv');A=read_csv(BASE/'aggregates.csv');M=read_csv(BASE/'primary_mismatch_clusters.csv');W=read_csv(BASE/'raw_within_correlations.csv');B=read_csv(BASE/'between_model_correlations.csv')
def save(fig,name):
 fig.tight_layout();fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),bbox_inches='tight');plt.close(fig)
def name(m,l):return ('Independent' if m=='independent' else 'OT')+f', λ={l:g}'
# 1: errors versus NFE; seed means averaged across evaluation splits, shaded SD across 3 seed means.
fig,ax=plt.subplots(2,2,figsize=(10,7))
for i,d in enumerate(['gmm','moons']):
 for m,l in [('independent',0),('independent',.01),('ot',0),('ot',.01)]:
  for solver,ls in [('euler','-'),('heun','--')]:
   rs=[r for r in R if r['family']=='robustness' and r['dataset']==d and r['method']==m and r['lam']==l and r['solver']==solver]
   for j,metric in enumerate(['rmse','sw2']):
    xx=[];yy=[];ss=[]
    for (n,),rr in sorted(group(rs,['nfe']).items()):
     v=[np.mean([q[metric] for q in rr if q['seed']==s]) for s in [42,43,44]];xx.append(n);yy.append(np.mean(v));ss.append(np.std(v,ddof=1))
    yy=np.array(yy);ss=np.array(ss);alpha=1 if l==0 else .5
    ax[i,j].plot(xx,yy,ls,color=colors[m],alpha=alpha,marker='o' if l==0 else 's',ms=3,label=name(m,l)+' / '+solver)
    ax[i,j].fill_between(xx,np.maximum(yy-ss,1e-8),yy+ss,color=colors[m],alpha=.045)
 for j in range(2):ax[i,j].set(xscale='log',xlabel='NFE',ylabel='Endpoint RMSE' if j==0 else 'Empirical SW₂ (256 projections)',title=d.upper());ax[i,j].grid(alpha=.2)
 ax[i,0].set_yscale('log')
ax[0,1].legend(fontsize=6,ncol=2)
save(fig,'01_nfe_curves')
# 2: objectively select largest predeclared mismatch contrast, label exploratory example.
best=max(M,key=lambda r:r['delta_sw2']);rs=sorted([r for r in R if r['id']==best['id'] and r['solver']==best['solver']],key=lambda r:r['nfe'])
rs=[r for r in rs if r['nfe']>=8] # display the prespecified refinement region; full curves are in Fig1/raw CSV
fig,ax=plt.subplots(1,2,figsize=(10,3.7));x=[r['nfe'] for r in rs]
for k,label,c in [('model_error_squared','Model M','#666666'),('numerical_distribution_squared','Numerical D','#0072B2'),('cross_term','Cross C','#D55E00'),('total_error_squared','Total M+D+C','#009E73')]:ax[0].plot(x,[r[k] for r in rs],'o-',ms=3,label=label,color=c)
ax[0].axhline(0,color='k',lw=.5);ax[0].set(xscale='log',xlabel='NFE',ylabel='Squared SW₂ terms');ax[0].legend(fontsize=8)
ax[1].plot(x,[r['rmse'] for r in rs],'o-',label='Endpoint RMSE');ax[1].plot(x,[r['sw2'] for r in rs],'s-',label='Generation SW₂');ax[1].axhline(rs[0]['reference_sw2'],ls='--',color='k',label='Reference SW₂');ax[1].set(xscale='log',xlabel='NFE',ylabel='Error');ax[1].legend()
fig.suptitle('Largest predeclared-contrast mismatch (descriptive case)\n'+best['id']+' / '+best['solver'],fontsize=9)
save(fig,'02_error_decomposition');(BASE/'figure_case.json').write_text(json.dumps(best,indent=2))
# 3: exact analytical formula, not an experimental observation.
n=np.arange(1,65);m=.5
fig,ax=plt.subplots(1,2,figsize=(9,3.4));ax[0].plot(n,m/n,label='Euler numerical RMSE');ax[0].plot(n,m*(1-1/n),label='Euler target W₂');ax[0].axhline(m,ls='--',color='k',label='Exact / Heun target W₂');ax[0].set(xscale='log',xlabel='NFE (Euler steps)',ylabel='Error');ax[0].legend()
for v,l in [(np.full_like(n,m*m,dtype=float),'M'),(m*m/n**2,'D'),(-2*m*m/n,'C'),(m*m*(1-1/n)**2,'Total')]:ax[1].plot(n,v,label=l)
ax[1].set(xscale='log',xlabel='Euler steps',ylabel='Squared W₂ terms');ax[1].legend();fig.suptitle('Analytical Gaussian translation: v(t,x)=c+t; target mean=c')
save(fig,'03_analytical_counterexample')
# 4: no adjacent NFE edge pooling; each point has 3 seed contrasts.
fig,ax=plt.subplots(2,2,figsize=(10,7))
for i,d in enumerate(['gmm','moons']):
 for key,rr in group([r for r in M if r['family']=='budget' and r['dataset']==d and r['solver']=='euler'],['method','lam']).items():
  xs=[];fr=[];gaps=[];sds=[]
  for (step,),sub in sorted(group(rr,['steps']).items()):xs.append(step);fr.append(np.mean([r['meaningful'] for r in sub]));gaps.append(np.mean([r['delta_sw2'] for r in sub]));sds.append(np.std([r['delta_sw2'] for r in sub],ddof=1))
  ax[i,0].plot(xs,fr,'o-',label=name(*key),color=colors[key[0]],alpha=1 if key[1]==0 else .5)
  ax[i,1].errorbar(xs,gaps,yerr=sds,fmt='o-',capsize=3,label=name(*key),color=colors[key[0]],alpha=1 if key[1]==0 else .5)
 ax[i,0].set(ylabel='Mismatch fraction (3 seeds)',ylim=(-.05,1.05),title=d.upper());ax[i,1].set(ylabel='ΔSW₂ (32 minus 8 NFE)',title=d.upper());ax[i,1].axhline(.01,ls=':',color='k');ax[i,1].axhline(0,lw=.5,color='k')
 for a in ax[i]:a.set(xlabel='Training updates',xticks=[500,1500,3000,6000]);a.legend(fontsize=7)
fig.suptitle('Euler 8→32: fixed contrast, one new evaluation split; SD across 3 seeds')
save(fig,'04_budget_mismatch')
# 5: one-factor controls, width separated; baseline uses shared budget checkpoint.
fig,ax=plt.subplots(1,3,figsize=(12,3.8));regimes=['base','modes16','anisotropic','batch64','width32'];labels=['8 modes','16 modes','Anisotropic','Batch 64','Width 32']
for method in ['independent','ot']:
 for k,metric in enumerate(['reference_sw2','rmse','sw2']):
  yy=[];ss=[]
  for regime in regimes:
   family='budget' if regime=='base' else ('capacity' if regime=='width32' else 'regime')
   sub=[r for r in R if r['family']==family and r['dataset']=='gmm' and r['regime']==regime and r['method']==method and r['lam']==0 and r['steps']==3000 and r['solver']=='euler' and r['nfe']==8]
   vals=[r[metric] for r in sub];yy.append(np.mean(vals));ss.append(np.std(vals,ddof=1))
  offset=-.08 if method=='independent' else .08;ax[k].errorbar(np.arange(5)+offset,yy,yerr=ss,fmt='o-',capsize=3,label=method,color=colors[method]);ax[k].set(xticks=np.arange(5),xticklabels=labels,title={'reference_sw2':'Reference SW₂','rmse':'Euler 8 endpoint RMSE','sw2':'Euler 8 generation SW₂'}[metric]);ax[k].tick_params(axis='x',rotation=35)
ax[0].legend();fig.suptitle('Controlled GMM comparisons, λ=0; mean ± SD of 3 seeds')
save(fig,'05_failure_regimes')
# 6: between-model pooled correlation explicitly distinct from within-model distribution.
fig,ax=plt.subplots(1,2,figsize=(10,4));pnames=['Integrated acceleration','Geometric excess','Propagated defect'];bp=['acceleration_squared','geometric_excess','propagated_defect8'];wp=['acceleration','geometry','predicted_error']
for i,p in enumerate(bp):
 r=next(r for r in B if r['family']=='robustness' and r['dataset']=='all' and r['method']=='all' and r['predictor']==p);ax[0].bar(i,r['rho'],color=['#0072B2','#E69F00','#009E73'][i])
vals=[[r['rho'] for r in W if r['family']=='robustness' and r['nfe']==8 and r['predictor']==p] for p in wp];ax[1].boxplot(vals,labels=pnames,showfliers=False)
for i,v in enumerate(vals):ax[1].scatter(np.full(len(v),i+1)+np.linspace(-.12,.12,len(v)),v,s=8,alpha=.55,color='k')
ax[0].set(xticks=range(3),xticklabels=pnames,title='Between models (36 configurations)');ax[1].set(title='Within each model (64 trajectories)')
for a in ax:a.set(ylabel='Spearman ρ, Euler 8 endpoint error',ylim=(-1.05,1.05));a.axhline(0,color='k',lw=.5);a.tick_params(axis='x',rotation=20)
fig.suptitle('Descriptive correlations, robustness split 0; propagated defect is post-hoc')
save(fig,'06_correlation_levels')
# 7: six configurations per data set; efficient points based on observed means only.
P=read_csv(BASE/'robustness_pareto.csv');fig,ax=plt.subplots(2,2,figsize=(10,8))
for i,d in enumerate(['gmm','moons']):
 for j,q in enumerate(['reference_sw2_mean','sw2_mean']):
  sub=[r for r in P if r['dataset']==d and r['quality']==q]
  for r in sub:
   ax[i,j].scatter(r['rmse'],r['distance'],color=colors[r['method']],marker='o' if r['lam']==0 else 's',s=55,edgecolors='k' if r['pareto'] else 'none');ax[i,j].annotate(name(r['method'],r['lam']),(r['rmse'],r['distance']),fontsize=6,xytext=(6,-18) if r['method']=='ot' and r['lam']==.01 else ((6,14) if r['method']=='ot' and r['lam']==0 else (3,4)),textcoords='offset points',arrowprops=dict(arrowstyle='-',lw=.4))
  front=sorted([r for r in sub if r['pareto']],key=lambda r:r['rmse']);ax[i,j].plot([r['rmse'] for r in front],[r['distance'] for r in front],'k:',lw=.8)
  ax[i,j].set(xlabel='Euler 8 endpoint RMSE',ylabel='Reference SW₂' if j==0 else 'Euler 8 SW₂',title=d.upper());ax[i,j].margins(.25);ax[i,j].set_xlim(left=0)
fig.suptitle('Observed-mean Pareto frontier; 3 seed × 3 split averages, no retuning')
save(fig,'07_pareto_frontier')
# Supplement: time position of defects and linearized propagation closure.
rs=[r for r in R if r['family']=='robustness' and r['dataset']=='gmm' and r['method']=='independent' and r['lam']==0 and r['seed']==42 and r['split']==0 and r['solver']=='euler' and r['nfe']==8];ident=rs[0]['id']
T=read_csv(BASE/'raw_defect_time.csv');G=read_csv(BASE/'raw_geometry.csv');fig,ax=plt.subplots(1,2,figsize=(10,3.5))
sub=[r for r in T if r['id']==ident and r['nfe']==8]
ax[0].plot([r['time'] for r in sub],[r['mean_local_defect'] for r in sub],'o-',label='Local defect');ax[0].plot([r['time'] for r in sub],[r['mean_propagated_defect'] for r in sub],'s-',label='Propagated contribution');ax[0].set(xlabel='Time',ylabel='Mean norm',title=ident);ax[0].legend(fontsize=8)
sub=[r for r in G if r['id']==ident];ax[1].scatter([r['error_8'] for r in sub],[r['predicted_error_8'] for r in sub],s=12);mx=max(max(r['error_8'],r['predicted_error_8']) for r in sub);ax[1].plot([0,mx],[0,mx],'k--');ax[1].set(xlabel='Actual endpoint error',ylabel='Linearized predicted error',title='Post-hoc closure, 64 trajectories')
save(fig,'S1_defect_propagation')
print('Saved 8 PDF/PNG figure pairs to',F)
