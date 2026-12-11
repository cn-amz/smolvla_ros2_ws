"""Real three-flex fixture; robot/policy not involved in this physics gate."""
import unittest
import mujoco
import numpy as np
from smolvla_mujoco_bridge.softbody_grasp_fixture import build_grasp_fixture, contact_report


class GraspFixtureTests(unittest.TestCase):
    def test_three_deformables_mass_and_no_rigid_fruit_shell(self):
        model = build_grasp_fixture()
        self.assertEqual(model.nflex, 3)
        self.assertEqual(model.ngeom, 1)  # only table
        self.assertEqual(model.neq, 0)
        self.assertAlmostEqual(model.body_mass.sum(), .136)
        self.assertTrue(np.all(model.flex_interp == 1))
        self.assertEqual(model.nv, 48)

    def test_dense_solver_comparison_is_explicit(self):
        model = build_grasp_fixture(jacobian='dense')
        self.assertEqual(model.opt.jacobian, mujoco.mjtJacobian.mjJAC_DENSE)

    def test_table_contact_is_not_reported_as_pad_grasp(self):
        model = build_grasp_fixture()
        data = mujoco.MjData(model)
        for _ in range(300):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        report = contact_report(model, data)
        self.assertGreater(report['other_support_normal_N'], .5)
        self.assertEqual(report['left_normal_N'], 0.)
        self.assertEqual(report['right_normal_N'], 0.)
        self.assertFalse(report['bilateral'])


if __name__ == '__main__':
    unittest.main()
