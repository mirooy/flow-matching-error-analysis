"""Shared synthetic robustness definitions."""
import json,csv,time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import cdist
from fmdynamics.synthetic import dataset,w2_squared
from regularization_train import model,ROOT
BASE=ROOT/'runs/robustness'

def target_data(name,n,seed,regime='base'):
 if regime in ['base','batch64','width32']:return dataset(name,n,seed)
 if name!='gmm':raise ValueError('Regime only defined for GMM')
 rng=np.random.default_rng(seed);k=16 if regime=='modes16' else 8
 labels=np.arange(n)%k;angles=(labels+1)*2*np.pi/k;centers=5*np.column_stack([np.cos(angles),np.sin(angles)])
 shift=rng.normal(size=(k,2))*1e-4;noise=rng.normal(size=(n,2))
 if regime=='anisotropic':noise*=np.array([np.sqrt(1.9),np.sqrt(.1)]) # trace=2, fixed determinant change
 x=centers+noise+shift[labels]
 return torch.tensor(x[rng.permutation(n)],dtype=torch.float32)

def centers(regime):
 k=16 if regime=='modes16' else 8;a=(np.arange(k)+1)*2*np.pi/k
 return 5*np.column_stack([np.cos(a),np.sin(a)])

def mode_stats(x,y,regime):
 cs=centers(regime);cov=np.array([1.9,.1]) if regime=='anisotropic' else np.ones(2)
 # Hard maximum-density component assignment for equal component weights/common diagonal cov.
 def mass(z):
  dist=(((z[:,None]-cs[None])**2)/cov).sum(2);lab=dist.argmin(1)
  return np.bincount(lab,minlength=len(cs))/len(z),dist.min(1)
 px,dx=mass(x);py,dy=mass(y)
 return dict(mode_mass_tv=float(abs(px-py).sum()/2),mode_mass_tv_nominal=float(abs(px-1/len(cs)).sum()/2),mode_coverage=float(np.mean(px>=.01)),off_mode_fraction=float(np.mean(dx>9.21034)))

def mmd2(x,y,bw):
 # Biased V-statistic: squared RKHS distance of empirical measures, nonnegative.
 a=np.exp(-cdist(x,x,'sqeuclidean')/(2*bw*bw)).mean();b=np.exp(-cdist(y,y,'sqeuclidean')/(2*bw*bw)).mean();cross=np.exp(-cdist(x,y,'sqeuclidean')/(2*bw*bw)).mean()
 return float(a+b-2*cross)

# Exact empirical inner-product expansion T=M+D+C, not a causal decomposition.
# NaN marks numerically undefined alignment (M*D<=1e-28); aggregation excludes nonfinite values and reports valid/undefined counts.
def decompose(low,ref,target,directions):
 u=directions/np.linalg.norm(directions,axis=1,keepdims=True)
 r=np.sort(ref@u.T,axis=0);l=np.sort(low@u.T,axis=0);q=np.sort(target@u.T,axis=0);b=r-q;d=l-r
 model2=float(np.mean(b*b));num2=float(np.mean(d*d));cross=float(2*np.mean(b*d));total2=float(np.mean((l-q)**2))
 residual=total2-model2-num2-cross
 assert abs(residual)<1e-10*(1+total2)
 assert abs(cross)<=2*np.sqrt(model2*num2)+1e-10
 return dict(model_error_squared=model2,numerical_distribution_squared=num2,cross_term=cross,total_error_squared=total2,identity_residual=residual,alignment=cross/(2*np.sqrt(model2*num2)) if model2*num2>1e-28 else float('nan'))

def save_csv(path,rows):
 if not rows:return
 path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def read_csv(path):
 with Path(path).open() as f:a=list(csv.DictReader(f))
 for r in a:
  for k,v in r.items():
   try:r[k]=float(v)
   except (ValueError,TypeError):pass
 return a
