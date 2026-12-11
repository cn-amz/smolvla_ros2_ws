"""MuJoCo regression tests; run with the mujoco_ur5_py312 interpreter."""
import unittest
import numpy as np
import mujoco

from smolvla_mujoco_bridge.scene import FruitScene


class GripperFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.scene = FruitScene(viewer=False)
        self.scene.reset()
        self.env = self.scene._environment

    def tearDown(self):
        self.scene.close()

    def test_command_does_not_teleport_joint_positions(self):
        env = self.env
        env._write_ag95_coordinate(.31)
        before = env.data.qpos.copy()
        env._advance_ag95_command(200)
        env.stabilize_ag95_after_step()
        np.testing.assert_array_equal(env.data.qpos, before)
        self.assertEqual(env.data.ctrl[env.gripper_actuator_id], 200)

    def test_feedback_reports_position_not_command(self):
        env = self.env
        env._write_ag95_coordinate(.31)
        env.data.ctrl[env.gripper_actuator_id] = 255
        self.assertAlmostEqual(float(self.scene.state()[6]), .31 / .93, places=5)

    def test_reset_preserves_effective_pad_friction(self):
        env = self.env
        for _ in range(2):
            self.scene.reset()
            gid = env.model.geom('ag95_left_pad_collision').id
            address = env.object_qpos_addrs['banana']
            env.data.qpos[address:address + 3] = env.data.geom_xpos[gid]
            mujoco.mj_forward(env.model, env.data)
            banana = env.model.body('banana').id
            contacts = [c for c in env.data.contact if gid in (c.geom1, c.geom2)
                        and banana in (env.model.geom_bodyid[c.geom1], env.model.geom_bodyid[c.geom2])]
            self.assertTrue(contacts)
            for contact in contacts:
                np.testing.assert_allclose(contact.friction[:2], [.8, .8])

    def test_friction_can_be_set_for_controlled_comparison(self):
        scene = FruitScene(pad_sliding_friction=.001)
        try:
            scene.reset()
            for gid in scene._environment._ag95_pad_geom_ids:
                self.assertAlmostEqual(scene._environment.model.geom_friction[gid, 0], .001)
        finally:
            scene.close()

    def test_invalid_friction_is_rejected(self):
        for friction in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                FruitScene(pad_sliding_friction=friction)

    def test_banana_finger_contact_is_not_excluded(self):
        env = self.env
        gid = env.model.geom('ag95_left_finger_collision').id
        address = env.object_qpos_addrs['banana']
        env.data.qpos[address:address + 3] = env.data.geom_xpos[gid]
        mujoco.mj_forward(env.model, env.data)
        banana = env.model.body('banana').id
        contacts = [c for c in env.data.contact
                    if ((c.geom1 == gid and env.model.geom_bodyid[c.geom2] == banana)
                        or (c.geom2 == gid and env.model.geom_bodyid[c.geom1] == banana))]
        self.assertTrue(contacts, 'finger overlap must generate physical contacts')

    def test_free_close_and_open_are_driven_by_physics(self):
        action = self.scene.state()
        action[6] = 1
        for _ in range(200):
            self.scene.step(action)
        self.assertGreater(self.scene.state()[6], .8)
        action[6] = 0
        for _ in range(200):
            self.scene.step(action)
        self.assertLess(self.scene.state()[6], .1)


if __name__ == '__main__':
    unittest.main()
