import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch,numpy as np
from medical_diagnostics import trajectory_diagnostics,feature_mmd2
class DiagnosticTests(unittest.TestCase):
 def test_time_affine_acceleration_and_variation(self):
  class Field(torch.nn.Module):
   def forward(self,t,x):return x*0+1+t
  r=trajectory_diagnostics(Field(),torch.zeros(2,1,28,28,dtype=torch.float64),lambda:None,32)
  self.assertAlmostEqual(r['material_acceleration_squared'],784.,places=8)
  # Integral t^2-t+1/4 is 1/12; trapezoidal bias for this quadratic is 1/(6N^2).
  self.assertAlmostEqual(r['velocity_variation'],784*(1/12+1/(6*32**2)),places=8)
 def test_empirical_mmd_identity(self):
  x=np.random.default_rng(1).normal(size=(12,245));self.assertAlmostEqual(feature_mmd2(x,x,3),0,places=12)
if __name__=='__main__':unittest.main()
