"""Secondary diagnostics. No test-trained representation or bandwidth selection."""
import time
import numpy as np
import torch
from scipy.spatial.distance import pdist, cdist

def feature_mmd2(x,y,bandwidth):
 def kernel(a,b):return np.exp(-cdist(a,b,'sqeuclidean')/(2*bandwidth**2)).mean()
 return float(kernel(x,x)+kernel(y,y)-2*kernel(x,y))

def trajectory_diagnostics(net,z,check_deadline,steps=32):
 """First <=8 shared particles, RK4 paths; AD material derivative, trapezoidal moments.
 These diagnostic paths are not the convergence-validated endpoint reference.
 """
 x=z[:8].detach().clone();vel=[];acc=[]
 for j in range(steps+1):
  check_deadline();t=torch.tensor(j/steps,dtype=x.dtype,device=x.device)
  with torch.enable_grad():
   v=net(t,x)
   _,a=torch.autograd.functional.jvp(lambda tt,xx:net(tt,xx),(t,x),(torch.ones_like(t),v.detach()),create_graph=False)
  vel.append(v.detach().flatten(1));acc.append(a.detach().flatten(1))
  if j<steps:
   with torch.no_grad():
    h=1/steps;k1=v.detach();k2=net(t+h/2,x+h*k1/2);k3=net(t+h/2,x+h*k2/2);k4=net(t+h,x+h*k3)
    x=x+h*(k1+2*k2+2*k3+k4)/6
 v=torch.stack(vel);a=torch.stack(acc);disp=(x-z[:len(x)]).flatten(1)
 a2=torch.trapezoid(a.square().sum(2),dx=1/steps,dim=0)
 variation=torch.trapezoid((v-disp[None]).square().sum(2),dx=1/steps,dim=0)
 return dict(material_acceleration_squared=float(a2.mean()),velocity_variation=float(variation.mean()),diagnostic_particles=len(x),diagnostic_steps=steps)
