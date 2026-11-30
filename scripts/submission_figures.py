"""Final vector plots from immutable records; optional native 28x28 endpoint display.
No training or image enhancement. Medical endpoint arrays are intentionally not
redistributed: provide your local evaluation artifact with --endpoints.
"""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]
a=argparse.ArgumentParser();a.add_argument('--output',type=Path,default=P/'runs/figures/submission');a.add_argument('--endpoints',type=Path);a.add_argument('--protocol',type=Path,default=P/'results/medical/frozen_protocol.json');args=a.parse_args();O=args.output;O.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.titlesize':10,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors=['#0072B2','#D55E00','#009E73','#CC79A7']
def save(f,n,png=False):
 f.savefig(O/(n+'.pdf'),dpi=600,bbox_inches='tight')
 if png:f.savefig(O/(n+'.png'),dpi=600,bbox_inches='tight')
 plt.close(f)
n=np.array([1,2,4,8,16,32,64]);f,ax=plt.subplots(1,2,figsize=(6.6,2),layout='constrained')
for i,(y,label) in enumerate([(1/n,'Numerical endpoint RMSE'),(1-1/n,'Target Wasserstein distance $W_2$')]):
 ax[i].semilogx(n,y,'o-',base=2,color=colors[i]);ax[i].set(xlabel='Euler steps (NFE)',ylabel=label,xticks=[1,4,16,64],xticklabels=['1','4','16','64'],title=['(a) More accurate integration','(b) Worse target fit'][i],ylim=(-.04,1.1))
ax[1].axhline(1,color='gray',ls=':',label='Exact learned flow');ax[1].legend();save(f,'gaussian_main')
d=json.load((P/'results/medical/interpretation.json').open());f,ax=plt.subplots(2,2,figsize=(6.6,4.2),layout='constrained');ax=ax.flat
for r in d['paired_metrics']['pixel']:ax[0].plot([8,16],r['endpoint_rmse_l2'],'o-',color=colors[r['split']],label=f"Subset {r['split']}")
for j,space in [(1,'pixel'),(2,'feature')]:
 for r in d['paired_metrics'][space]:ax[j].plot([8,16],r['sw2'],'o-',color=colors[r['split']])
for c,(key,label) in enumerate([('model_error_squared','M: reference–target'),('numerical_distribution_squared','D: numerical–reference'),('cross_term','C: signed alignment'),('total_error_squared','T: numerical–target')]):
 ax[3].plot([8,16],np.mean([r[key] for r in d['paired_metrics']['pixel']],axis=0),'o-',color=colors[c],label=label)
for a,label,title in zip(ax,['Euclidean endpoint RMSE','Pixel $SW_{2,K}$','Pooling-feature $SW_{2,K}$','Squared pixel projected units'],['(a) Numerical accuracy','(b) Pixel distributional fit','(c) Feature distributional fit','(d) Pixel error accounting']):a.set(xlabel='Heun NFE',ylabel=label,title=title,xticks=[8,16])
ax[0].legend();ax[3].axhline(0,color='gray',lw=.6);ax[3].legend(fontsize=7);save(f,'medical_final',True)
if args.endpoints:
 z=np.load(args.endpoints);fp=json.load(args.protocol.open());idx=fp['test_indices'];print('index type',type(idx).__name__)
 selected=(idx['0'] if isinstance(idx,dict) else idx[0])[:4]
 f=plt.figure(figsize=(6.6,5.2),layout='constrained');sf=f.subfigures(2,1,height_ratios=[1,3]);sf[0].suptitle('A. Real held-out images (unpaired)',fontsize=11);sf[1].suptitle('B. Generated samples: same initial noise by column',fontsize=11)
 top=sf[0].subplots(1,4);bottom=sf[1].subplots(3,4)
 for row,(key,axes) in enumerate([('target',top),('heun_8',bottom[0]),('heun_16',bottom[1]),('reference',bottom[2])]):
  for j,a in enumerate(axes):
   a.imshow(z[key][j,0],cmap='gray',vmin=-1,vmax=1,interpolation='nearest');a.set_xticks([]);a.set_yticks([])
   if j==0:a.set_ylabel(['Real','Heun 8','Heun 16','DOP853'][row])
   if row==0:a.set_title(f'Test index {selected[j]}',fontsize=8)
   if row==1:a.set_title(f'Noise index {j}',fontsize=8)
 save(f,'medical_native',True)
 manifest={'seed':42,'checkpoint':15000,'subset':0,'sample_positions':[0,1,2,3],'test_indices':selected,'endpoint_sha256':hashlib.sha256(args.endpoints.read_bytes()).hexdigest(),'normalization':[-1,1],'interpolation':'nearest','display_clipping_only':True,'native_shape':[28,28]}
 (O/'medical_native_selection.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(O)
# Controlled synthetic evidence: separate numerical and distributional axes.
r=list(csv.DictReader((P/'results/baseline/seed_aggregates.csv').open()));q=list(csv.DictReader((P/'results/regularization/baseline_quantile_cancellation.csv').open()))
f,axes=plt.subplots(2,2,figsize=(6.6,3.8),layout='constrained');ax=axes.flat
for m,c in [('independent',colors[0]),('ot',colors[1])]:
 for solver,ls in [('euler','-'),('heun','--')]:
  z=sorted([x for x in r if x['dataset']=='gmm' and x['method']==m and x['solver']==solver],key=lambda x:float(x['nfe']))
  ax[0].errorbar([float(x['nfe']) for x in z],[float(x['endpoint_rmse_mean']) for x in z],yerr=[float(x['endpoint_rmse_sd']) for x in z],fmt='o'+ls,ms=3,color=c,label=('Independent' if m=='independent' else 'Minibatch OT')+' / '+solver.title())
ax[0].set(xscale='log',yscale='log',xlabel='NFE',ylabel='Endpoint RMSE',title='(a) GMM: mean ± seed SD');ax[0].legend(fontsize=8,ncol=1,loc='lower left',framealpha=.9)
z=[next(x for x in q if x['model']=='gmm_43_independent' and x['solver']=='heun_'+str(n)) for n in [8,16]]
for i,key,ylabel in [(1,'rmse','Endpoint RMSE'),(2,'low_sw2','Target $SW_{2,K}$')]:
 ax[i].plot([8,16],[float(x[key]) for x in z],'o-',color=colors[i-1]);ax[i].set(xticks=[8,16],xlabel='Heun NFE',ylabel=ylabel,title=['','(b) Fixed field: numerical error','(c) Same field: target fit'][i])
ax[2].axhline(float(z[0]['reference_sw2']),ls=':',color='gray',label='Reference fit');ax[2].legend(fontsize=8)
for j,x in enumerate(z):
 v=[float(x['reference_sw2'])**2,float(x['sw_discretization_squared']),float(x['cross_term']),float(x['low_sw2'])**2]
 ax[3].bar(np.arange(4)+(j-.5)*.32,v,width=.3,color=colors[j],label=f'NFE {[8,16][j]}')
ax[3].axhline(0,color='gray',lw=.6);ax[3].set(xticks=range(4),xticklabels=['M','D','C','T'],ylabel='Squared projected units',title='(d) Quantile accounting');ax[3].legend(fontsize=8);save(f,'synthetic_final')

# C.1: full-precision retained validation aggregates, without recomputation.
V=list(csv.DictReader((P/'results/regularization/seed_aggregates.csv').open()))
f,axes=plt.subplots(2,3,figsize=(7.2,3.6),layout='constrained')
for i,(data,dataset) in enumerate([('gmm','GMM'),('moons','Two Moons')]):
 for method,label,c in [('independent','Independent',colors[0]),('ot','Minibatch OT',colors[1])]:
  rr=sorted([r for r in V if r['split']=='validation' and r['dataset']==data and r['method']==method and r['solver']=='euler' and float(r['nfe'])==8],key=lambda r:float(r['lam']))
  assert len(rr)==5
  for j,metric in enumerate(['rmse','reference_sw2','sw2']):
   axes[i,j].errorbar(range(5),[float(r[metric+'_mean']) for r in rr],yerr=[float(r[metric+'_sd']) for r in rr],fmt='o-',color=c,ms=3,label=label)
   axes[i,j].set(xticks=range(5),xticklabels=['0','.001','.01','.1','1'],xlabel=r'$\lambda$',title=dataset,ylabel=['Numerical RMSE','Reference $SW_{2,K}$','Euler-8 $SW_{2,K}$'][j])
axes[0,0].legend(fontsize=8)
save(f,'regularization_validation')
A=list(csv.DictReader((P/'results/medical/aggregates.csv').open()))
for r in A:
 for k in ['step','nfe','mean','seed_mean_sd']:r[k]=float(r[k])
def records(step,space,solver,metric):return sorted([r for r in A if r['step']==step and r['space']==space and r['solver']==solver and r['metric']==metric],key=lambda r:r['nfe'])
# C.2: taller panels and readable native-size fonts.
f,axes=plt.subplots(1,3,figsize=(7,2.7),layout='constrained')
for ax,step in zip(axes,[5000,15000,30000]):
 for sol,mark,c in [('euler','o',colors[0]),('heun','s',colors[1])]:
  rs=records(step,'pixel',sol,'endpoint_rmse_per_pixel');ax.errorbar([r['nfe'] for r in rs],[r['mean'] for r in rs],yerr=[r['seed_mean_sd'] for r in rs],marker=mark,ms=4,capsize=2,color=c,label=sol.title())
 ax.set(xscale='log',yscale='log',xlabel='NFE',title=f'{step//1000}k updates',xticks=[2,8,32,64],xticklabels=['2','8','32','64'])
axes[0].set_ylabel('Per-pixel endpoint RMS');axes[0].legend(fontsize=9)
save(f,'medical_numerical_convergence')
# C.3: the same six panels and their reference means.
f,axes=plt.subplots(2,3,figsize=(7,4.1),layout='constrained')
for i,space in enumerate(['pixel','feature']):
 for j,step in enumerate([5000,15000,30000]):
  ax=axes[i,j]
  for sol,c in [('euler',colors[0]),('heun',colors[1])]:
   rs=records(step,space,sol,'sw2');ax.errorbar([r['nfe'] for r in rs],[r['mean'] for r in rs],yerr=[r['seed_mean_sd'] for r in rs],marker='o',ms=3,capsize=2,color=c,label=sol.title())
  ref=next(r['mean'] for r in A if r['step']==step and r['space']==space and r['metric']=='reference_sw2');ax.axhline(ref,color='black',ls='--',label='Reference')
  ax.set(xscale='log',xlabel='NFE',title=f'{step//1000}k updates',xticks=[2,8,32,64],xticklabels=['2','8','32','64'])
  if j==0:ax.set_ylabel(('Pixel' if i==0 else 'Pooling-feature')+' $SW_{2,K}$')
axes[0,0].legend(fontsize=8)
save(f,'medical_distribution_quality')
# C.4: preserve all cells, common color normalization and unrounded classification.
rows=list(csv.DictReader((P/'results/medical/contrasts.csv').open()));limit=max(abs(float(r['delta_sw2'])/float(r['threshold'])) for r in rows)
f,axes=plt.subplots(3,4,figsize=(7.2,7.3),layout='constrained')
for i,step in enumerate([5000,15000,30000]):
 for j,(solver,space) in enumerate([('euler','pixel'),('euler','feature'),('heun','pixel'),('heun','feature')]):
  ax=axes[i,j];rs=[r for r in rows if int(float(r['step']))==step and r['solver']==solver and r['space']==space];v=np.zeros((3,3))
  for r in rs:
   y=int(float(r['seed']))-42;x=int(float(r['split']));v[y,x]=float(r['delta_sw2'])/float(r['threshold'])
   ax.text(x+.5,y+.5,f'{v[y,x]:.1f}'+('*' if int(float(r['meaningful'])) else ''),ha='center',va='center',fontsize=10)
  im=ax.pcolormesh(np.arange(4),np.arange(4),v,cmap='coolwarm',vmin=-limit,vmax=limit,rasterized=False)
  ax.set(xlim=(0,3),ylim=(3,0),xticks=np.arange(3)+.5,yticks=np.arange(3)+.5,xticklabels=[0,1,2],yticklabels=[42,43,44],xlabel='Subset',title=f'{step//1000}k: {solver.title()}\n{space.title()}')
  if j==0:ax.set_ylabel('Seed')
cb=f.colorbar(im,ax=axes,location='bottom',shrink=.8,aspect=35,label='SW increase / frozen threshold');cb.solids.set_rasterized(False);cb.solids.set_edgecolor("face")
save(f,'complete_medical_contrasts')
