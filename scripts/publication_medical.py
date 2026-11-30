"""Re-render the main quantile plot from saved metrics; no training or GPU required."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
b=Path(__file__).resolve().parents[1];d=json.loads((b/'results/medical/interpretation.json').read_text())
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
f,ax=plt.subplots(1,3,figsize=(10,2.7));c=d['paired_metrics']['pixel'];x=[8,16]
for r in c:
 ax[0].plot(x,r['endpoint_rmse_l2'],'o-',label=f"Subset {r['split']}")
 ax[1].plot(x,r['sw2'],'o-')
ax[0].set(xlabel='Heun NFE',ylabel='Euclidean endpoint RMSE',title='(a) Seed 42, 15k updates',xticks=x);ax[0].legend(fontsize=7)
ax[1].set(xlabel='Heun NFE',ylabel='Pixel SW2',title='(b) Same three test subsets',xticks=x)
for key,label in [('model_error_squared','M'),('numerical_distribution_squared','D'),('cross_term','C'),('total_error_squared','T')]:ax[2].plot(x,np.mean([r[key] for r in c],axis=0),'o-',label=label)
ax[2].axhline(0,color='gray',lw=.5);ax[2].set(xlabel='Heun NFE',ylabel='Squared projected units',title='(c) Decomposition: subset mean',xticks=x);ax[2].legend(ncol=2,fontsize=7)
out=b/'runs/figures/publication';out.mkdir(parents=True,exist_ok=True);f.tight_layout();f.savefig(out/'medical_main.pdf');plt.close(f)
f.savefig(out/'medical_main.png',dpi=200)
