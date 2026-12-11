"""The contact governor must unload compressed pads without blocking opening."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from banana_residual.contact_guard import ContactGuard

class ContactGuardTests(unittest.TestCase):
 def test_healthy_identity_and_inputs_unchanged(self):
  g=ContactGuard();u=np.array([1.,2.,3.,4.,5.,6.,.8]);before=u.copy()
  v,info=g.apply(u,.6,[1.,.9,.8]);np.testing.assert_array_equal(v,u);np.testing.assert_array_equal(before,u);self.assertFalse(info['active'])
 def test_compression_caps_closure_not_arm(self):
  g=ContactGuard();u=np.ones(7)*.8;v,info=g.apply(u,.6,[.9,.03,.8])
  self.assertLess(v[6],.6);np.testing.assert_array_equal(v[:6],u[:6]);self.assertTrue(info['intervened'])
 def test_opening_is_never_blocked(self):
  v,_=ContactGuard().apply(np.zeros(7),.6,[.9,.03,.8]);self.assertEqual(v[6],0.)
 def test_hysteresis_and_reset(self):
  g=ContactGuard();u=np.ones(7)
  g.apply(u,.6,[1.,.03,.8]);_,i=g.apply(u,.6,[1.,.07,.8]);self.assertTrue(i['active'])
  _,i=g.apply(u,.6,[1.,.15,.8]);self.assertFalse(i['active'])
  g.apply(u,.6,[1.,.03,.8]);g.reset();self.assertFalse(g.active)
 def test_successful_reference_compression_is_not_intervened(self):
  u=np.ones(7);v,i=ContactGuard().apply(u,.6,[.7,.5,.06318987228741185])
  np.testing.assert_array_equal(v,u);self.assertFalse(i['intervened'])
 def test_early_unload_requires_banana_and_pad_compression(self):
  u=np.ones(7);v,i=ContactGuard().apply(u,.6,[.55,.2,.8])
  self.assertTrue(i['intervened']);self.assertLess(v[6],.6)
  v,i=ContactGuard().apply(u,.6,[.7,.2,.8])
  np.testing.assert_array_equal(v,u);self.assertFalse(i['intervened'])
 def test_nonfinite_rejected(self):
  with self.assertRaises(ValueError):ContactGuard().apply(np.zeros(7),.6,[1.,np.nan,.8])

class TrilinearGuardTests(unittest.TestCase):
 def guard(self):
  return ContactGuard(protocol='trilinear_v1',volume_measure='trilinear')
 def test_unloads_before_unchanged_physics_boundary(self):
  from banana_residual.core import model_limit_reason,VOLUME_LIMITS
  for volumes in ([.9,.59,.9],[.9,.9,.59],[.59,.9,.9]):
   with self.subTest(volumes=volumes):
    self.assertIsNone(model_limit_reason(volumes,VOLUME_LIMITS['trilinear']))
    action=np.array([1,2,3,4,5,6,.8],float)
    actual,info=self.guard().apply(action,.6,volumes)
    self.assertTrue(info['intervened']);self.assertLess(actual[6],.6)
    np.testing.assert_array_equal(actual[:6],action[:6])
  self.assertEqual(model_limit_reason([.9,.499,.9],VOLUME_LIMITS['trilinear']),'pad_compression')
 def test_hysteresis_healthy_identity_and_reset(self):
  g=self.guard();u=np.ones(7)
  np.testing.assert_array_equal(g.apply(u,.6,[.9,.65,.9])[0],u)
  self.assertTrue(g.apply(u,.6,[.9,.59,.9])[1]['active'])
  self.assertTrue(g.apply(u,.6,[.9,.65,.9])[1]['active'])
  self.assertFalse(g.apply(u,.6,[.9,.71,.9])[1]['active'])
  g.apply(u,.6,[.9,.59,.9]);g.reset()
  np.testing.assert_array_equal(g.apply(u,.6,[.9,.65,.9])[0],u)
 def test_never_blocks_opening_and_bounds_unload(self):
  for actual in (0.,.02,.6):
   for command in (0.,.1,1.):
    u=np.ones(7);u[6]=command
    result,_=self.guard().apply(u,actual,[.51,.51,.51])
    self.assertGreaterEqual(result[6],0.)
    self.assertLessEqual(result[6],command)
    self.assertGreaterEqual(result[6],min(command,max(0.,actual-.04)))
 def test_protocol_mismatch_is_rejected(self):
  with self.assertRaises(ValueError):ContactGuard(protocol='trilinear_v1',volume_measure='tetra')
  with self.assertRaises(ValueError):ContactGuard(protocol='unknown',volume_measure='trilinear')
 def test_exact_boundaries_preserve_hysteresis_and_opening_strength(self):
  g=self.guard();u=np.ones(7)
  self.assertFalse(g.apply(u,.6,[.9,.60,.9])[1]['active'])
  self.assertAlmostEqual(g.apply(u,.6,[.9,.59,.9])[0][6],.585)
  self.assertAlmostEqual(g.apply(u,.6,[.9,.54,.9])[0][6],.56)
  self.assertAlmostEqual(g.apply(u,.6,[.9,.65,.9])[0][6],.59)
  self.assertTrue(g.apply(u,.6,[.9,.70,.9])[1]['active'])
  self.assertFalse(g.apply(u,.6,[.9,.701,.9])[1]['active'])
