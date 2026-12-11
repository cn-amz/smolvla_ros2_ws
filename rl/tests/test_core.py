import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from banana_residual.core import ResidualLimiter,LiftTask

def metric(h=0.,contact=True,table=False):
 return dict(banana_bottom_clearance_m=h,pad_banana_contacts={'left_pad':int(contact),'right_pad':int(contact)},banana_table_contacts=int(table),banana_minus_pad_midpoint_world=[0.,0.,.02])

class CoreTests(unittest.TestCase):
 def test_zero_identity(self):
  b=np.zeros((5,7)); b[:,0]=np.linspace(0,1,5)
  np.testing.assert_array_equal(ResidualLimiter().apply(b,np.zeros(7))[0],b)
 def test_bounds_slew_and_reset(self):
  l=ResidualLimiter(); _,r=l.apply(np.zeros((5,7)),np.ones(7)*10)
  self.assertLessEqual(abs(r[:,:6]).max(),.02+1e-8);self.assertLessEqual(abs(r[:,6]).max(),.1+1e-8)
  self.assertLessEqual(abs(np.diff(np.r_[np.zeros((1,7)),r],axis=0)[:,:6]).max(),.004+1e-8)
  l.reset(); np.testing.assert_array_equal(l.previous,np.zeros(7))
 def test_conservative_scale(self):
  scale=np.array([.004]*6+[.02],np.float32)
  _,residual=ResidualLimiter(scale).apply(np.zeros((5,7)),np.ones(7))
  np.testing.assert_allclose(residual[-1],scale,atol=1e-8)
  self.assertTrue(np.all(np.abs(np.diff(np.r_[np.zeros((1,7)),residual],axis=0))<=scale/5+1e-8))
 def test_reject_nonfinite(self):
  with self.assertRaises(ValueError): ResidualLimiter().apply(np.zeros((5,7)),[float('nan')]*7)
 def test_table_start_not_drop(self):
  t=LiftTask()
  for _ in range(300): self.assertFalse(t.advance(metric(table=True))['dropped'])
 def test_transient_lift_and_continuous_success_once(self):
  t=LiftTask()
  for _ in range(100): self.assertFalse(t.advance(metric(.04))['success'])
  t.advance(metric(0,table=True));t=LiftTask()
  events=[t.advance(metric(.04)) for _ in range(210)]
  self.assertEqual(sum(e['new_success'] for e in events),1);self.assertTrue(events[-1]['success'])
 def test_drop_after_stable_lift(self):
  t=LiftTask()
  for _ in range(21):t.advance(metric(.04))
  self.assertTrue(t.advance(metric(0,False,True))['dropped'])

if __name__=='__main__':unittest.main()
