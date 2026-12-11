"""Camera image axes must follow recorded OpenCV optics without moving hardware."""
import unittest
import numpy as np
import mujoco
from test_pad_volume_measure import build
from teleop.sim_mounts import PARK_FLANGE_T_D435I_OPTICAL

def flange_camera(env):
 d,m=env.data,env.model;fid=m.site('attachment_site').id;cid=m.camera('d435i_rgb_camera').id
 r=d.site_xmat[fid].reshape(3,3)
 t=np.eye(4);t[:3,:3]=r.T@d.cam_xmat[cid].reshape(3,3);t[:3,3]=r.T@(d.cam_xpos[cid]-d.site_xpos[fid]);return t

class WristCameraTests(unittest.TestCase):
 def test_camera_pixels_right_up_correspond_to_opencv_right_down(self):
  env=build(volume_measure='trilinear',gravity_compensation='arm_bias',wrist_camera_convention='opencv')
  try:
   env.reset()
   expected=PARK_FLANGE_T_D435I_OPTICAL@np.diag([1.,-1.,-1.,1.])
   np.testing.assert_allclose(flange_camera(env),expected,atol=1e-6,rtol=0)
   self.assertEqual(env._replay_config['wrist_camera_convention'],'opencv')
  finally:env.close()
 def test_camera_change_preserves_body_geometry_and_full_physics_replay(self):
  legacy=build(volume_measure='trilinear',gravity_compensation='arm_bias')
  corrected=build(volume_measure='trilinear',gravity_compensation='arm_bias',wrist_camera_convention='opencv')
  try:
   self.assertEqual(legacy.wrist_camera_convention,'legacy')
   for field in ('body_pos','body_quat','body_mass','geom_pos','geom_quat','cam_pos','site_pos','site_quat'):
    np.testing.assert_array_equal(getattr(legacy.model,field),getattr(corrected.model,field))
   other_cameras=np.arange(legacy.model.ncam)!=legacy.model.camera('d435i_rgb_camera').id
   np.testing.assert_array_equal(legacy.model.cam_quat[other_cameras],corrected.model.cam_quat[other_cameras])
   for env in (legacy,corrected):env.reset()
   def state(env):
    a=np.empty(mujoco.mj_stateSize(env.model,env._state_spec));mujoco.mj_getState(env.model,env.data,a,env._state_spec);return a
   np.testing.assert_array_equal(state(legacy),state(corrected))
   action=legacy.get_smolvla_state()
   for _ in range(20):
    legacy.step(action);corrected.step(action)
    np.testing.assert_array_equal(state(legacy),state(corrected))
    np.testing.assert_array_equal(legacy._volume_ratios(),corrected._volume_ratios())
  finally:legacy.close();corrected.close()
 def test_unknown_convention_rejected(self):
  with self.assertRaises(ValueError):build(wrist_camera_convention='rotate_body')
if __name__=='__main__':unittest.main()
