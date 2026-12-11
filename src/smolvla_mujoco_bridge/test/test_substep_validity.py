"""Regression for seed 1004: catch accepted microstep compression before collapse."""
import json,sys,unittest
from pathlib import Path
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'rl'),str(ROOT.parent/'gello_teleop')]
from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
from banana_residual.core import model_limit_reason
SNAPSHOT=ROOT/'docs/rl-eval50-paired-20260924/environment/physics_failures/failure-1790213554673524150-86636.npz'

class SubstepValidityTests(unittest.TestCase):
 def test_saved_failure_stops_at_first_accepted_boundary_and_reset_clears_it(self):
  with np.load(SNAPSHOT) as z:
   meta=json.loads(str(z['metadata']));before=z['before'].copy();action=z['action'].copy()
  env=SoftBodyEnvironment(**meta['config'])
  try:
   mujoco.mj_setState(env.model,env.data,before,meta['state_spec']);mujoco.mj_forward(env.model,env.data)
   split=np.cumsum([len(a['elements']) for a in env._assets])[:-1]
   env.validity_check=lambda ratios:model_limit_reason([x.min() for x in np.split(ratios,split)])
   t=env.data.time
   env.step(action)
   self.assertEqual(env.model_limit,'pad_compression')
   self.assertAlmostEqual(env.data.time-t,.000375,places=9)
   self.assertTrue(env._healthy);self.assertTrue(np.isfinite(env.data.qpos).all())
   self.assertGreater(env._volume_ratios().min(),0)
   with self.assertRaisesRegex(RuntimeError,'reset required'):env.step(action)
   state,_=env.reset();self.assertIsNone(env.model_limit)
   t=env.data.time;env.step(state);self.assertAlmostEqual(env.data.time-t,.01)
  finally:env.close()

if __name__=='__main__':unittest.main()
