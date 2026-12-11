import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
import train_residual_ppo as training
from banana_residual.env import BananaResidualEnv
class WristProtocolTests(unittest.TestCase):
 def test_camera_protocol_gets_its_own_reference_and_is_not_a_ppo_parameter(self):
  params,protocol=training.prepare_training_config(dict(gamma=.99,volume_measure='trilinear',gravity_compensation='arm_bias',wrist_camera_convention='opencv'))
  self.assertEqual(params,dict(gamma=.99))
  self.assertEqual(protocol['wrist_camera_convention'],'opencv')
  old=training.zero_baseline_reference('trilinear','arm_bias')
  new=training.zero_baseline_reference('trilinear','arm_bias','opencv')
  self.assertNotEqual(old,new)
  with self.assertRaises(ValueError):training.zero_baseline_reference('tetra','none','opencv')
  with self.assertRaises(ValueError):training.zero_baseline_reference('trilinear','arm_bias','unknown')
 def test_bad_camera_protocol_rejected_before_worker_creation(self):
  with self.assertRaises(ValueError):BananaResidualEnv('/this-path-must-not-be-created',wrist_camera_convention='unknown')
if __name__=='__main__':unittest.main()
