"""Real MuJoCo material tests: mass, elastic motion, reset, no rigid fallback."""
import unittest
import numpy as np
import mujoco

from smolvla_mujoco_bridge.softbody_model import build_material_model, load_asset
from smolvla_mujoco_bridge.softbody_mesh import signed_volumes


class MaterialTests(unittest.TestCase):
    def test_banana_mass_and_free_nodes(self):
        model = build_material_model('banana')
        self.assertEqual(model.nflex, 1)
        self.assertEqual(int(model.flex_dim[0]), 3)
        self.assertAlmostEqual(float(model.body_mass.sum()), .12, places=9)
        self.assertEqual(model.nv, 3 * model.nflexvert)
        self.assertEqual(model.neq, 0)
        self.assertEqual(model.ngeom, 1)  # floor only; no rigid banana shell

    def test_pad_only_rear_face_pinned(self):
        model = build_material_model('pad')
        asset = load_asset('pad')
        self.assertEqual(model.nv, 3 * (len(asset['points']) - len(asset['pins'])))
        self.assertAlmostEqual(float(model.body_mass.sum()), .008, places=9)
        self.assertTrue(np.all(asset['points'][asset['pins'], 0] >= .0044))

    def test_unforced_material_is_stationary_and_resettable(self):
        for name in ('banana', 'pad'):
            with self.subTest(name=name):
                model = build_material_model(name)
                data = mujoco.MjData(model)
                initial = data.qpos.copy()
                for _ in range(20):
                    mujoco.mj_step(model, data)
                np.testing.assert_allclose(data.qpos, initial, atol=1e-8)
                data.qvel[:] = .001
                mujoco.mj_step(model, data)
                mujoco.mj_resetData(model, data)
                np.testing.assert_array_equal(data.qpos, initial)

    def test_displaced_pad_has_restoring_force_not_kinematic_projection(self):
        model = build_material_model('pad')
        data = mujoco.MjData(model)
        data.qpos[0] = 1e-5
        mujoco.mj_forward(model, data)
        self.assertLess(data.qfrc_passive[0], 0)
        self.assertEqual(data.qpos[0], 1e-5)
        self.assertTrue(np.all(signed_volumes(data.flexvert_xpos,
                                            load_asset('pad')['elements']) > 0))


if __name__ == '__main__':
    unittest.main()
