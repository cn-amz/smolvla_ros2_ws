import importlib.util,json,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SCRIPT=ROOT/'scripts/convert_pick_banana_lerobot.py'
class ConversionTests(unittest.TestCase):
 def setUp(self):
  self.assertTrue(SCRIPT.exists(),'audited batch converter missing')
  s=importlib.util.spec_from_file_location('converter',SCRIPT);self.m=importlib.util.module_from_spec(s);s.loader.exec_module(self.m)
 def tick(self,g=1000,cmd=0):
  return {'robot':{'q_rad':[0]*6},'requested_q_rad':[.1]*6,'gripper':None if g is None else {'position_0_1000':g},'gripper_ctrl_0_255':cmd}
 def test_measured_openness_is_converted_to_closure(self):
  s,a,measured=self.m.state_action(self.tick(1000,255));self.assertEqual(s[6],0);self.assertEqual(a[6],1);self.assertTrue(measured)
  s,a,_=self.m.state_action(self.tick(0,0));self.assertEqual(s[6],1);self.assertEqual(a[6],0)
 def test_missing_measurement_uses_command_and_is_flagged(self):
  s,a,measured=self.m.state_action(self.tick(None,127.5));self.assertEqual(s[6],.5);self.assertEqual(a[6],.5);self.assertFalse(measured)
 def test_invalid_values_rejected_not_clipped(self):
  for t in [self.tick(-1),self.tick(1001),self.tick(1000,256),self.tick(1000,float('nan')),dict(self.tick(),requested_q_rad=[0]*5),dict(self.tick(),robot={'q_rad':[float('nan')]*6})]:
   with self.assertRaises(ValueError):self.m.state_action(t)
 def test_path_cannot_escape_session(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):self.m.safe_path(Path(d),'../outside.npy')
 def test_future_camera_reference_is_rejected(self):
  with self.assertRaises(ValueError):self.m.check_camera_time(100,101)
  self.assertEqual(self.m.check_camera_time(100,90),10)
if __name__=='__main__':unittest.main()
