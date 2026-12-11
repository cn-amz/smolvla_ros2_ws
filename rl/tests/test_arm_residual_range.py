"""An optional wider arm range must leave gripper and zero actions unchanged."""
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'rl'), str(ROOT/'scripts')]
from banana_residual import core
import train_residual_ppo as training

class ArmRangeTests(unittest.TestCase):
    def test_wider_arm_range_gripper_bounds_and_reset(self):
        self.assertTrue(callable(getattr(core, 'residual_scale', None)), 'explicit arm-only action protocol required')
        default = core.residual_scale(.2, 1.)
        wide = core.residual_scale(.2, 20.)
        np.testing.assert_array_equal(default, core.SCALE*.2)
        np.testing.assert_allclose(wide[:6], .08)
        self.assertEqual(wide[6], default[6])
        a, b = core.ResidualLimiter(default), core.ResidualLimiter(wide)
        base = np.zeros((5, 7), np.float32)
        np.testing.assert_array_equal(a.apply(base, np.zeros(7))[0], b.apply(base, np.zeros(7))[0])
        _, r = b.apply(base, np.ones(7))
        np.testing.assert_allclose(r[-1], wide)
        self.assertTrue(np.all(np.abs(np.diff(np.vstack([np.zeros(7), r]), axis=0)) <= wide/5+1e-8))
        b.reset()
        np.testing.assert_array_equal(b.apply(base, np.zeros(7))[1], 0)
        for invalid in (0, -1, 21, float('nan'), True):
            with self.assertRaises(ValueError): core.residual_scale(.2, invalid)

    def test_action_protocol_does_not_reach_ppo(self):
        params, protocol = training.prepare_training_config(dict(gamma=.99, arm_residual_multiplier=20))
        self.assertEqual(params, {'gamma': .99})
        self.assertEqual(protocol['arm_residual_multiplier'], 20)
        with self.assertRaises(ValueError):
            training.prepare_training_config(dict(arm_residual_multiplier=100))
