from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parents[1];F=O/'runs/figures/publication';F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
c=['#2166ac','#b2182b','#555555'];f,a=plt.subplots(1,3,figsize=(6.5,1.65),layout='constrained');t=np.linspace(0,1,100)
a[0].plot(t,t*0+1,label="g(t)=t",color=c[0]);a[0].plot(t,2*t,label="g(t)=t²",color=c[1]);a[0].set(xlabel='Time t',ylabel="Speed g′(t)",title='(a) Same line, different timing');a[0].legend(frameon=False,loc='upper left');a[0].text(.4,.15,'G=0 for both',fontsize=7)
n=np.array([1,2,4,8,16,32]);a[1].semilogx(n,1/n,'o-',label='Endpoint RMSE',color=c[0],ms=3);a[1].semilogx(n,1-1/n,'s-',label='Target W₂',color=c[1],ms=3);a[1].set(xlabel='Euler NFE',ylabel='Distance',title='(b) Gaussian translation');a[1].legend(frameon=False,loc='center right',fontsize=7)
for y,d in [(0,-.8),(1,-.2)]:
 a[2].annotate('',xy=(1,y),xytext=(0,y),arrowprops=dict(arrowstyle='->',color=c[2],lw=2));a[2].annotate('',xy=(1+d,y+.15),xytext=(1,y+.15),arrowprops=dict(arrowstyle='->',color=c[0],lw=2));a[2].plot([1+d],[y+.15],'o',color=c[1],ms=4);a[2].text(.15,y-.23,'b=1',fontsize=7);a[2].text(.44,y+.27,'d='+str(d),fontsize=7)
a[2].set(xlim=(-.05,1.1),ylim=(-.4,1.65),yticks=[0,1],yticklabels=['Coarse','Refined'],xlabel='Signed error (quantile coordinate)',title='(c) Less cancellation');a[2].axvline(0,c='gray',lw=.6);a[2].set_xticks([0,.5,1]);a[2].text(.02,1.47,'Smaller |d|, larger |b+d|',fontsize=7)
for ext in ['pdf','png']:f.savefig(F/('gaussian_counterexample.'+ext),dpi=300,bbox_inches='tight')
plt.close(f)

# Empirical figure: same immutable baseline data, larger legend text for A4 print.
import csv
E=O/'results'
C=['#2166ac','#b2182b','#1b7837','#762a83']
def rows(p):return list(csv.DictReader(open(p)))
def val(r,k):return float(r[k])
def save(fig,name):
 for ext in ['pdf','png']:fig.savefig(F/(name+'.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig)
r=rows(E/'baseline/seed_aggregates.csv'); q=rows(E/'regularization/baseline_quantile_cancellation.csv')
f,a=plt.subplots(1,3,figsize=(6.5,1.92),layout='constrained')
for m,col in [('independent',C[0]),('ot',C[1])]:
 for s,ls in [('euler','-'),('heun','--')]:
  z=sorted([x for x in r if x['dataset']=='gmm' and x['method']==m and x['solver']==s],key=lambda x:val(x,'nfe'))
  a[0].errorbar([val(x,'nfe') for x in z],[val(x,'endpoint_rmse_mean') for x in z],yerr=[val(x,'endpoint_rmse_sd') for x in z],fmt='o'+ls,markersize=2,color=col,label=('I' if m=='independent' else 'OT')+' '+s.title())
a[0].set(xscale='log',yscale='log',xlabel='NFE (model calls)',ylabel='Endpoint RMSE',title='(a) GMM: matched NFE');a[0].legend(frameon=False,ncol=1,fontsize=7,loc='lower left',labelspacing=.2)
z=[next(x for x in q if x['model']=='gmm_43_independent' and x['solver']=='heun_'+str(n)) for n in [8,16]]
for k,l,c in [('rmse','Numerical RMSE',C[0]),('low_sw2','Target SW₂',C[1])]:a[1].plot([8,16],[val(x,k) for x in z],'o-',label=l,color=c)
a[1].axhline(val(z[0],'reference_sw2'),ls=':',color='gray',label='Reference SW₂');a[1].set(xticks=[8,16],xlabel='Heun NFE',ylabel='Distance',title='(b) Seed 43: post-hoc example');a[1].legend(frameon=False,fontsize=7,loc='center right')
for j,x in enumerate(z):
 v=[val(x,'reference_sw2')**2,val(x,'sw_discretization_squared'),val(x,'cross_term'),val(x,'low_sw2')**2]
 a[2].bar(np.arange(4)+(j-.5)*.32,v,width=.3,label='NFE '+str([8,16][j]),color=C[j])
a[2].axhline(0,color='gray',lw=.6);a[2].set(xticks=range(4),xticklabels=['M','D','C','T'],ylabel='Squared SW₂ terms',title='(c) Less negative alignment');a[2].legend(frameon=False,fontsize=7);save(f,'synthetic_solver_comparison')
