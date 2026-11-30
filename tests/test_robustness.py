import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from robustness_common import decompose,mmd2,target_data,mode_stats
class Robustness(unittest.TestCase):
 def test_decomposition_and_cancellation(self):
  rng=np.random.default_rng(2);z=rng.normal(size=(128,2));direction=rng.normal(size=(31,2));target=z+np.array([1,0]);ref=z+np.array([2,0]);coarse=target.copy()
  d=decompose(coarse,ref,target,direction)
  self.assertAlmostEqual(d['total_error_squared'],0);self.assertAlmostEqual(d['cross_term'],-2*d['model_error_squared']);self.assertAlmostEqual(d['identity_residual'],0)
  fine=decompose((target+ref)/2,ref,target,direction)
  self.assertLess(fine['numerical_distribution_squared'],d['numerical_distribution_squared']);self.assertGreater(fine['total_error_squared'],d['total_error_squared'])
 def test_random_identity(self):
  g=np.random.default_rng(7);a=[g.normal(size=(55,2)) for _ in range(3)];d=decompose(*a,g.normal(size=(17,2)));self.assertLess(abs(d['identity_residual']),1e-12)
 def test_mmd_empirical_metric(self):
  g=np.random.default_rng(8);x=g.normal(size=(50,2));y=x+2
  self.assertAlmostEqual(mmd2(x,x,1.),0,places=12);self.assertGreater(mmd2(x,y,1.),0)
 def test_capacity_batch_share_target(self):
  for reg in ['width32','batch64']:np.testing.assert_array_equal(target_data('gmm',1000,31415,'base'),target_data('gmm',1000,31415,reg))
 def test_mode_metrics(self):
  x=target_data('gmm',1024,3).numpy();s=mode_stats(x,x,'base');self.assertEqual(s['mode_mass_tv'],0);self.assertEqual(s['mode_coverage'],1)
if __name__=='__main__':unittest.main()
