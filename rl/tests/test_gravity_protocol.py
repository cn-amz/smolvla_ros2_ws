import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
import train_residual_ppo as training


class GravityProtocolTests(unittest.TestCase):
    def test_protocol_is_not_ppo_argument_and_reference_is_paired(self):
        params, protocol = training.prepare_training_config(dict(gamma=.99,
            volume_measure='trilinear', gravity_compensation='arm_bias'))
        self.assertEqual(params, {'gamma': .99})
        self.assertEqual(protocol['gravity_compensation'], 'arm_bias')
        reference = training.zero_baseline_reference('trilinear', 'arm_bias')
        self.assertNotEqual(reference, training.zero_baseline_reference('trilinear', 'none'))
        self.assertIn('gravity-compensation', str(reference))
        with self.assertRaises(ValueError):
            training.prepare_training_config({'gravity_compensation': 'all'})
        with self.assertRaises(ValueError):
            training.zero_baseline_reference('tetra', 'arm_bias')
