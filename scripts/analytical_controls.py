"""Run analytic controls and generate raw data + scientific figures (no training)."""
from pathlib import Path
import csv, json, math, time
import numpy as np
import torch
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fmdynamics.core import acceleration, acceleration_fd, integrate_fixed, gaussian_ot_matrix

root=Path(__file__).resolve().parents[1]
start=time.perf_counter()
torch.set_num_threads(1);torch.manual_seed(2026)
D=torch.float64
out=root/'runs'/'theoretical';out.mkdir(parents=True,exist_ok=True)
figdir=root/'runs/figures';figdir.mkdir(parents=True,exist_ok=True)
rows=[];alpha=.6
for n in [1,2,4,8,16,32,64,128]:
    x=torch.zeros(1,1,dtype=D)
    for name,field,exact in [('constant',lambda t,x:torch.ones_like(x),1.),
        ('straight_variable_speed',lambda t,x:torch.ones_like(x)*(1-alpha+2*alpha*t),1.),
        ('exponential',lambda t,x:x,math.e)]:
        initial=torch.ones_like(x) if name=='exponential' else x
        for method in ['euler','heun']:
            trajectory,nfe=integrate_fixed(field,initial,n,method)
            rows.append({'case':name,'method':method,'steps':n,'nfe':nfe,
                         'endpoint_error':abs(float(trajectory[-1])-exact)})
with (out/'solver_errors.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
fdrows=[]
theta=torch.tensor(.7,dtype=D,requires_grad=True)
x=torch.randn(16,2,dtype=D);t=x.new_tensor(.3);field=lambda t,x:theta*x+t*t
exact=acceleration(field,t,x);g=torch.autograd.grad(exact.square().mean(),theta)[0]
for eps in [1e-1,3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,1e-5,1e-6]:
    fd=acceleration_fd(field,t,x,eps);gf=torch.autograd.grad(fd.square().mean(),theta)[0]
    fdrows.append({'epsilon':eps,'value_rmse':float((fd-exact).square().mean().sqrt()),'parameter_gradient_error':abs(float(gf-g))})
with (out/'fd_errors.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=fdrows[0]);writer.writeheader();writer.writerows(fdrows)
a=solve_ivp(lambda t,x:x,(0,1),[1.],method='DOP853',rtol=1e-8,atol=1e-10,max_step=.2)
b=solve_ivp(lambda t,x:x,(0,1),[1.],method='DOP853',rtol=1e-10,atol=1e-12,max_step=.1)
assert a.success and b.success
summary={'kind':'analytic controls; no learned model evidence','seed':2026,'dtype':'float64','device':'cpu',
 'reference_endpoint_difference':abs(float(a.y[0,-1]-b.y[0,-1])),
 'reference_exact_error':abs(float(b.y[0,-1]-math.e)),'reference_nfe':[a.nfev,b.nfev],
 'solver_orders':{},'gpu_hours':0}
for method in ['euler','heun']:
    er=[r['endpoint_error'] for r in rows if r['case']=='exponential' and r['method']==method]
    summary['solver_orders'][method]=math.log2(er[-2]/er[-1])
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(12,3.5))
ts=np.linspace(0,1,200)
axes[0].plot(ts,ts,label='constant speed');axes[0].plot(ts,(1-alpha)*ts+alpha*ts**2,label='variable speed')
axes[0].set(xlabel='Time',ylabel='Position along the same line',title='Same geometric path and endpoint');axes[0].legend()
for case,method,label in [('straight_variable_speed','euler','Straight, variable speed: Euler'),('exponential','euler','Exponential: Euler'),('exponential','heun','Exponential: Heun')]:
    rr=[r for r in rows if r['case']==case and r['method']==method]
    axes[1].loglog([r['nfe'] for r in rr],[r['endpoint_error'] for r in rr],'.-',label=label)
axes[1].set(xlabel='Function evaluations (NFE)',ylabel='Absolute endpoint error',title='Solver error at matched NFE');axes[1].legend(fontsize=7)
for key,label in [('value_rmse','Acceleration value RMSE'),('parameter_gradient_error','Parameter gradient error')]:
    axes[2].loglog([r['epsilon'] for r in fdrows],[r[key] for r in fdrows],'.-',label=label)
axes[2].set(xlabel='Finite-difference step',ylabel='Absolute error',title='Finite differences converge to AD');axes[2].legend(fontsize=8)
fig.tight_layout();fig.savefig(figdir/'theoretical_verification.png',dpi=200);fig.savefig(figdir/'theoretical_verification.pdf')
summary['wall_seconds']=time.perf_counter()-start
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
