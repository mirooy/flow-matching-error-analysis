import unittest,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from regularization_train import model
from fmdynamics.core import acceleration,integrate_fixed,sliced_w2
class Regularization(unittest.TestCase):
 def test_acceleration_parameter_gradient(self):
  # v=w*x+t*b => a=b+w*(w*x+t*b); tangent must NOT be detached.
  w=torch.tensor(.7,dtype=torch.float64,requires_grad=True);b=torch.tensor(.3,dtype=torch.float64)
  x=torch.tensor([[1.,2.]],dtype=torch.float64);t=torch.tensor(.4,dtype=torch.float64)
  a=acceleration(lambda t,x:w*x+t*b,t,x);loss=a.square().mean();grad=torch.autograd.grad(loss,w)[0]
  exact=b+w*(w*x+t*b);expected=(2*exact*(2*w*x+t*b)).mean()
  torch.testing.assert_close(a,exact);torch.testing.assert_close(grad,expected)
 def test_counterexample(self):
  z=torch.zeros(4,1,dtype=torch.float64)
  def field(t,x):return torch.ones_like(x)*(1+2*t)
  for n in [1,2,4,8]:
   e,nfe=integrate_fixed(field,z,n,'euler');h,_=integrate_fixed(field,z,n,'heun')
   torch.testing.assert_close(e[-1],torch.full_like(z,2-1/n));torch.testing.assert_close(h[-1],torch.full_like(z,2))
 def test_finite_projection_coupling_bound(self):
  g=torch.Generator().manual_seed(4);x=torch.randn(32,2,generator=g,dtype=torch.float64);y=x+.2*torch.randn(32,2,generator=g,dtype=torch.float64);d=torch.randn(17,2,generator=g,dtype=torch.float64);d=d/d.norm(dim=1,keepdim=True)
  bound=(((y-x)@d.T).square().mean()).sqrt();self.assertLessEqual(float(sliced_w2(x,y,d)),float(bound)+1e-12)
 def test_smooth_model_acceleration_fd(self):
  torch.manual_seed(4);net=model(8).double();x=torch.randn(5,2,dtype=torch.float64);t=torch.tensor(.4,dtype=torch.float64);v=net(t,x);eps=1e-5
  finite=(net(t+eps,x+eps*v)-net(t-eps,x-eps*v))/(2*eps)
  torch.testing.assert_close(acceleration(net,t,x),finite,atol=1e-8,rtol=1e-6)
if __name__=='__main__':unittest.main()
