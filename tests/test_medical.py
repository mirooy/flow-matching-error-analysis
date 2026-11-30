import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch,numpy as np
from medical_model import UNet,features,fixed
from medical_core import reference
from robustness_common import decompose
class Tests(unittest.TestCase):
 def test_unet_batch_independence_and_time(self):
  torch.set_num_threads(1);torch.manual_seed(1);m=UNet(16).double();x=torch.randn(2,1,28,28,dtype=torch.float64)
  with torch.no_grad():
   self.assertTrue(torch.allclose(m(.3,x),torch.cat([m(.3,z[None]) for z in x]),atol=1e-10));self.assertEqual(m(torch.tensor([.1,.4]),x).shape,x.shape)
 def test_feature_definition(self):
  x=torch.ones(2,1,28,28,dtype=torch.float64);f=features(x);self.assertEqual(f.shape,(2,245));self.assertTrue(torch.allclose(f.norm(dim=1),torch.ones(2,dtype=torch.float64)))
 def test_matched_nfe_and_reference(self):
  class Affine(torch.nn.Module):
   def __init__(self):super().__init__();self.calls=0
   def forward(self,t,x):self.calls+=1;return torch.ones_like(x)*(1+t)
  m=Affine();z=torch.zeros(1,1,28,28,dtype=torch.float64);low={}
  for sol in ['euler','heun']:
   m.calls=0;y=fixed(m,z,sol,8);self.assertEqual(m.calls,8);self.assertTrue(torch.allclose(y,torch.full_like(y,1.5-(1/16 if sol=='euler' else 0))))
  # Avoid an exact-zero solver error when testing the scale-dependent convergence criterion.
  low={'euler_8':fixed(m,z,'euler',8)};ref,info=reference(m,z,low,torch.device('cpu'));self.assertTrue(info['converged']);self.assertTrue(torch.allclose(ref,torch.full_like(ref,1.5)))
 def test_high_dimensional_identity_both_spaces(self):
  g=torch.Generator().manual_seed(12);x=[torch.randn(7,1,28,28,generator=g,dtype=torch.float64) for _ in range(3)]
  for transform in [lambda y:y.flatten(1),features]:
   a,b,c=[transform(y).numpy() for y in x];u=np.random.default_rng(4).normal(size=(13,a.shape[1]));r=decompose(a,b,c,u);self.assertLess(abs(r['identity_residual']),1e-12)
if __name__=='__main__':unittest.main()
