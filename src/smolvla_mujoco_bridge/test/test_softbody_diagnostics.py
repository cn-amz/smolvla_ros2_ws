"""Fail closed on numerical reset; finite coordinates alone are insufficient."""
import unittest
import numpy as np
import mujoco
from smolvla_mujoco_bridge.softbody_model import build_material_model, load_asset
from smolvla_mujoco_bridge.softbody_diagnostics import checked_step


class DiagnosticTests(unittest.TestCase):
    def test_detects_mujoco_automatic_reset_on_acceleration_failure(self):
        model = build_material_model('pad')
        data = mujoco.MjData(model)
        data.qvel[0] = 1e20
        with self.assertRaises(RuntimeError):
            checked_step(model, data, load_asset('pad')['elements'])

    def test_advances_healthy_state(self):
        model = build_material_model('pad')
        data = mujoco.MjData(model)
        checked_step(model, data, load_asset('pad')['elements'])
        self.assertAlmostEqual(data.time, .001)
        self.assertTrue(np.isfinite(data.qpos).all())


if __name__ == '__main__':
    unittest.main()
