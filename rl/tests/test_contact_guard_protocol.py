"""Guard selection must agree between training, worker and evaluation."""
import sys,unittest,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import train_residual_ppo as training
from banana_residual.env import BananaResidualEnv

class GuardProtocolTests(unittest.TestCase):
 def test_protocol_is_not_forwarded_to_ppo(self):
  params,protocol=training.prepare_training_config(dict(gamma=.99,volume_measure='trilinear',gravity_compensation='arm_bias',contact_guard_protocol='trilinear_v1'))
  self.assertEqual(params,dict(gamma=.99))
  self.assertEqual(protocol['contact_guard_protocol'],'trilinear_v1')
  self.assertEqual(training.prepare_training_config({})[1]['contact_guard_protocol'],'legacy')
 def test_training_rejects_incompatible_guard(self):
  for fields in ({'contact_guard_protocol':'trilinear_v1'}, {'volume_measure':'trilinear','contact_guard_protocol':'typo'}):
   with self.assertRaises(ValueError):training.prepare_training_config(fields)
 def test_environment_rejects_mismatch_before_creating_worker_or_directory(self):
  with tempfile.TemporaryDirectory() as folder:
   target=Path(folder)/'must-not-exist'
   with self.assertRaises(ValueError):BananaResidualEnv(target,volume_measure='tetra',contact_guard_protocol='trilinear_v1')
   self.assertFalse(target.exists())
