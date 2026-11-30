import unittest
import torch
from fmdynamics.synthetic import exact_independent_moments,bank_moments,pair_batch,dataset,Velocity
class BaselineChecks(unittest.TestCase):
 def test_finite_target_moments_at_zero(self):
    y=torch.tensor([[-2.,0.],[2.,0.]],dtype=torch.float64);x=torch.tensor([[.2,.7]],dtype=torch.float64);s=.1
    m,v=exact_independent_moments(x,0.,y,s)
    torch.testing.assert_close(m,-x/(1+s*s))
    torch.testing.assert_close(v,torch.tensor([4+2*s*s/(1+s*s)],dtype=torch.float64))
 def test_single_target_moments(self):
    y=torch.tensor([[2.,-1.]],dtype=torch.float64);x=torch.tensor([[.2,.7]],dtype=torch.float64);t=.3;s=.1;c=(1-t)**2+s*s
    m,v=exact_independent_moments(x,t,y,s)
    torch.testing.assert_close(m,y-(1-t)/c*(x-t*y))
    torch.testing.assert_close(v,torch.tensor([2*s*s/c],dtype=torch.float64))
 def test_pair_bank_constant_u(self):
    x0=torch.tensor([[0.,0.],[1.,2.]],dtype=torch.float64);x1=x0+2
    m,v,ess=bank_moments(x0,.5,x0,x1)
    torch.testing.assert_close(m,torch.full_like(m,2))
    torch.testing.assert_close(v,torch.zeros_like(v))
    self.assertTrue(torch.all(ess>=1))
 def test_matching_reduces_cost_before_resampling(self):
    y=dataset('gmm',1000,31415)
    _,_,_,pre,cost=pair_batch(y,32,torch.Generator().manual_seed(42),'ot')
    self.assertLessEqual(cost,pre)
 def test_model_batch_independence(self):
    torch.manual_seed(42);net=Velocity().double();x=torch.randn(5,2,dtype=torch.float64);t=x.new_tensor(.3)
    torch.testing.assert_close(net(t,x),torch.cat([net(t,row[None]) for row in x]))
if __name__=='__main__':unittest.main()
