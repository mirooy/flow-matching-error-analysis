"""Rebuild paper plots from compact recorded data, without training or medical images."""
from pathlib import Path
import subprocess,sys,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
for name in ['publication_synthetic.py','publication_medical.py']:
 subprocess.run([sys.executable,str(ROOT/'scripts'/name)],check=True)
F=ROOT/'runs/figures/publication';rows=list(csv.DictReader((ROOT/'results/medical/contrasts.csv').open()))
plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
fig,axes=plt.subplots(3,4,figsize=(10,6),layout='constrained')
limit=max(abs(float(r['delta_sw2'])/float(r['threshold'])) for r in rows)
for i,step in enumerate([5000,15000,30000]):
 for j,(solver,space) in enumerate([('euler','pixel'),('euler','feature'),('heun','pixel'),('heun','feature')]):
  rs=[r for r in rows if int(float(r['step']))==step and r['solver']==solver and r['space']==space];a=axes[i,j]
  values=np.empty((3,3))
  for r in rs:
   y=int(float(r['seed']))-42;x=int(float(r['split']));v=float(r['delta_sw2'])/float(r['threshold']);values[y,x]=v
   a.text(x,y,f'{v:.1f}'+('*' if int(r['meaningful']) else ''),ha='center',va='center',fontsize=7)
  im=a.imshow(values,cmap='coolwarm',vmin=-limit,vmax=limit)
  a.set(title=f'{step//1000}k: {solver}, {space}',xticks=[0,1,2],yticks=[0,1,2],yticklabels=[42,43,44],xlabel='Subset',ylabel='Seed')
fig.colorbar(im,ax=axes,label='SW increase / frozen threshold',shrink=.8)
fig.savefig(F/'complete_medical_contrasts.pdf');plt.close(fig)
rows=list(csv.DictReader((ROOT/'results/regularization/seed_aggregates.csv').open()))
fig,axes=plt.subplots(2,3,figsize=(9,5),layout='constrained')
for i,data in enumerate(['gmm','moons']):
 for j,(metric,label) in enumerate([('rmse','Endpoint RMSE'),('reference_sw2','Reference SW2'),('sw2','Euler-8 SW2')]):
  for method in ['independent','ot']:
   rs=sorted([r for r in rows if r['split']=='validation' and r['dataset']==data and r['method']==method and r['solver']=='euler' and float(r['nfe'])==8],key=lambda r:float(r['lam']))
   axes[i,j].errorbar(range(5),[float(r[metric+'_mean']) for r in rs],yerr=[float(r[metric+'_sd']) for r in rs],marker='o',label=method)
  axes[i,j].set(xticks=range(5),xticklabels=['0','.001','.01','.1','1'],xlabel='lambda',ylabel=label,title=data.upper())
axes[0,0].legend();fig.savefig(F/'regularization_validation.pdf');plt.close(fig)
print('Rebuilt publication plots in runs/figures/publication')
