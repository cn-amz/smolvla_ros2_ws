import unittest
from smolvla_mujoco_bridge.softbody_grasp_fixture import grasp_gates


class GraspMetricsTests(unittest.TestCase):
    def test_numerically_stable_table_supported_object_is_not_success(self):
        gates = grasp_gates(stable=True, hold_samples=2000, clearance=0.,
                            slip=.05, support=1.17, bilateral_fraction=0.,
                            penetration=.00015, released=True)
        self.assertFalse(all(gates.values()))
        self.assertFalse(gates['clearance'])
        self.assertFalse(gates['no_other_support'])

    def test_missing_hold_samples_never_passes(self):
        gates = grasp_gates(stable=True, hold_samples=0, clearance=.05,
                            slip=0., support=0., bilateral_fraction=1.,
                            penetration=0., released=True)
        self.assertFalse(gates['hold_completed'])

    def test_all_physical_gates_required(self):
        gates = grasp_gates(stable=True, hold_samples=2000, clearance=.04,
                            slip=.003, support=0., bilateral_fraction=1.,
                            penetration=.0005, released=True)
        self.assertTrue(all(gates.values()))


if __name__ == '__main__':
    unittest.main()
