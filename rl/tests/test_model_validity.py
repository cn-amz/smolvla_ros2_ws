import unittest
from banana_residual import core
class ModelValidityTests(unittest.TestCase):
 def test_severe_banana_compression_does_not_require_pad_compression(self):
  check=getattr(core,'model_limit_reason',None)
  self.assertIsNotNone(check)
  self.assertEqual(check([.14,.99,.42]),'banana_compression')
  self.assertEqual(check([.8,.02,.2]),'pad_compression')
  self.assertIsNone(check([.68,.41,.063]))
  with self.assertRaises(ValueError):check([float('nan'),1,1])
