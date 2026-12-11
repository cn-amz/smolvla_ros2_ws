"""Simulation-only bias feedforward: sag, scope, force ownership and replay."""
import unittest
from unittest.mock import patch
import mujoco
import numpy as np
from test_pad_volume_measure import build
from smolvla_mujoco_bridge.softbody_environment import HOME


class GravityCompensationTests(unittest.TestCase):
    def test_bias_feedforward_removes_static_arm_sag(self):
        errors = []
        for mode in ('none', 'arm_bias'):
            env = build(volume_measure='trilinear', gravity_compensation=mode)
            try:
                env.reset()
                for _ in range(100):
                    env.step(np.r_[HOME, 0.])
                errors.append(np.max(np.abs(env.data.qpos[env.arm_qpos_addrs]-HOME)))
                self.assertEqual(env._replay_config['gravity_compensation'], mode)
            finally:
                env.close()
        self.assertGreater(errors[0], .005)
        self.assertLess(errors[1], .001)
        self.assertLess(errors[1], errors[0]/10)

    def test_only_arm_dofs_receive_current_bias_and_external_forces_survive(self):
        env = build(gravity_compensation='arm_bias')
        try:
            env.reset()
            original = np.linspace(0, .01, env.model.nv)
            env.data.qfrc_applied[:] = original
            arm = env.model.jnt_dofadr[env.arm_joint_ids]
            other = np.setdiff1d(np.arange(env.model.nv), arm)
            observed = []
            real_step2 = mujoco.mj_step2
            def capture(m, d):
                observed.append(d.qfrc_applied.copy())
                np.testing.assert_allclose(d.qfrc_applied[arm]-original[arm], d.qfrc_bias[arm], atol=1e-12)
                np.testing.assert_array_equal(d.qfrc_applied[other], original[other])
                real_step2(m, d)
            env._compression = env._banana_compression = None
            with patch.object(mujoco, 'mj_step2', side_effect=capture):
                env.step(np.r_[HOME, 0.])
            self.assertGreater(len(observed), 0)
            np.testing.assert_array_equal(env.data.qfrc_applied, original)
            self.assertFalse(np.any(env.model.body_gravcomp))
        finally:
            env.close()

    def test_reset_replay_and_default_protocol(self):
        env = build(gravity_compensation='arm_bias', volume_measure='trilinear')
        try:
            snapshots = []
            for _ in range(2):
                env.reset()
                for i in range(20):
                    env.step(np.r_[HOME + .0001*i, .1])
                state = np.empty(mujoco.mj_stateSize(env.model, env._state_spec))
                mujoco.mj_getState(env.model, env.data, state, env._state_spec)
                snapshots.append(state)
            np.testing.assert_array_equal(*snapshots)
        finally:
            env.close()
        env = build()
        try:
            self.assertEqual(env.gravity_compensation, 'none')
            self.assertEqual(env._replay_config['gravity_compensation'], 'none')
        finally:
            env.close()
        with self.assertRaises(ValueError):
            build(gravity_compensation='all')


if __name__ == '__main__':
    unittest.main()
