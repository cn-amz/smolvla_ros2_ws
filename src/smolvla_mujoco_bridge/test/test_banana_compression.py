"""Banana high-compression response: real compiled geometry and virtual work."""
import sys
import unittest
from pathlib import Path
import mujoco
import numpy as np
from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
from smolvla_mujoco_bridge.softbody_compression import compression_energy_forces
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT.parent/'gello_teleop'))
CONFIG=dict(scene_xml=ROOT.parent/'gello_teleop/scenes/scene_desktop_fruit_pick_place.xml',external_camera_calibration=ROOT.parent/'gello_teleop/calibration/external_20260729/calibration_result.json')

class BananaCompressionTests(unittest.TestCase):
 def test_compiled_rest_shape_and_large_compression_virtual_work(self):
  env=SoftBodyEnvironment(**CONFIG)
  try:
   response=getattr(env,'_banana_compression',None)
   self.assertIsNotNone(response,'banana must have its own high-compression response')
   m,d=env.model,env.data;fid=env._flex_ids[0];start=m.flex_nodeadr[fid]
   bodies=m.flex_nodebodyid[start:start+8];addresses=[m.jnt_qposadr[m.body_jntadr[b]] for b in bodies]
   dofs=[m.jnt_dofadr[m.body_jntadr[b]] for b in bodies]
   mujoco.mj_forward(m,d);rest=d.xpos[bodies].copy();center=rest.mean(0)
   np.testing.assert_allclose(response.force(m,d),0,atol=1e-9)
   for adr,pos in zip(addresses,rest):d.qpos[adr+2]=-.7*(pos[2]-center[2])
   mujoco.mj_forward(m,d);force=response.force(m,d).copy()
   self.assertGreater(np.linalg.norm(force),1.)
   translated=np.array([force[a:a+3] for a in dofs])
   np.testing.assert_allclose(translated.sum(0),0,atol=1e-8)
   np.testing.assert_allclose(np.cross(d.xpos[bodies],translated).sum(0),0,atol=1e-8)
   vert=m.flex_vertadr[fid]
   def energy():
    mujoco.mj_fwdKinematics(m,d)
    return compression_energy_forces(d.flexvert_xpos[vert:vert+m.flex_vertnum[fid]],response.asset['elements'],response.reference,response.bulk)[0]
   for adr,dof in zip(addresses,dofs):
    for axis in range(3):
     old=d.qpos[adr+axis];eps=1e-7
     d.qpos[adr+axis]=old+eps;plus=energy();d.qpos[adr+axis]=old-eps;minus=energy();d.qpos[adr+axis]=old
     self.assertAlmostEqual(force[dof+axis],-(plus-minus)/(2*eps),delta=2e-5)
  finally:env.close()

 def test_small_strain_motion_matches_explicit_legacy_physics(self):
  revised=SoftBodyEnvironment(**CONFIG);legacy=SoftBodyEnvironment(**CONFIG,banana_compression_barrier=False)
  try:
   a=revised.reset()[0];legacy.reset()
   for _ in range(20):revised.step(a);legacy.step(a)
   np.testing.assert_array_equal(revised.data.qpos,legacy.data.qpos)
   np.testing.assert_array_equal(revised.data.qvel,legacy.data.qvel)
   self.assertTrue(revised._replay_config['banana_compression_barrier'])
   self.assertFalse(legacy._replay_config['banana_compression_barrier'])
  finally:revised.close();legacy.close()

if __name__=='__main__':unittest.main()
