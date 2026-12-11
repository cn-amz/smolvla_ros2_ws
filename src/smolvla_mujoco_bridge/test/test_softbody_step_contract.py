"""Physical time and replay contracts for configurable soft-scene frame skip."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT.parent / 'gello_teleop'))

from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
from smolvla_mujoco_bridge.softbody_mesh import signed_volumes
from smolvla_mujoco_bridge.scene import DEFAULT_SCENE_PATH, DEFAULT_EXTERNAL_CAMERA_CALIBRATION


@unittest.skipUnless(hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE'), 'requires patched MuJoCo 3.13')
class SoftbodyStepContractTests(unittest.TestCase):
    def make_env(self, **kwargs):
        env = SoftBodyEnvironment(scene_xml=DEFAULT_SCENE_PATH,
            external_camera_calibration=DEFAULT_EXTERNAL_CAMERA_CALIBRATION, **kwargs)
        self.addCleanup(env.close)
        return env

    def test_invalid_counts_are_rejected_before_model_construction(self):
        for value in (True, False, np.bool_(True), 0, -1, 1.0, 3.5, '3', None):
            with self.subTest(value=value):
                with patch('smolvla_mujoco_bridge.softbody_environment.build_soft_robot_model',
                           side_effect=AssertionError('model construction must not be reached')):
                    with self.assertRaises(ValueError):
                        self.make_env(steps_per_policy=value)

    def test_requested_count_controls_step_but_not_reset_duration(self):
        env = self.make_env(steps_per_policy=np.int64(3))
        state, _ = env.reset()
        self.assertAlmostEqual(env.data.time, .5, places=10)
        start = env.data.time
        env.step(state)
        self.assertAlmostEqual(env.data.time - start, .003, places=10)
        self.assertEqual(env.steps_per_policy, 3)
        self.assertEqual(env.model.opt.timestep, .001)

    def test_config_roundtrip_preserves_nondefault_step_duration(self):
        env = self.make_env(steps_per_policy=7)
        config = json.loads(json.dumps(env._replay_config))
        self.assertEqual(config.get('steps_per_policy'), 7)
        restored = SoftBodyEnvironment(**config)
        self.addCleanup(restored.close)
        state, _ = restored.reset()
        restored.step(state)
        self.assertAlmostEqual(restored.data.time, .507, places=10)

    def test_legacy_config_defaults_to_ten_substeps(self):
        env = self.make_env()
        config = dict(env._replay_config)
        config.pop('steps_per_policy', None)
        restored = SoftBodyEnvironment(**config)
        self.addCleanup(restored.close)
        state, _ = restored.reset()
        restored.step(state)
        self.assertAlmostEqual(restored.data.time, .51, places=10)

    def test_failure_snapshot_records_live_frame_skip(self):
        env = self.make_env(steps_per_policy=3)
        state, _ = env.reset()
        # FruitScene and the RL worker can set this public field after construction.
        env.steps_per_policy = 7
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {'SMOLVLA_SOFTBODY_FAILURE_DIR': folder}):
                with patch.object(env, '_integrate', side_effect=RuntimeError('injected physics failure')):
                    with self.assertRaisesRegex(RuntimeError, 'snapshot='):
                        env.step(state)
            snapshots = list(Path(folder).glob('failure-*.npz'))
            self.assertEqual(len(snapshots), 1)
            with np.load(snapshots[0]) as saved:
                metadata = json.loads(str(saved['metadata']))
            self.assertEqual(metadata['config'].get('steps_per_policy'), 7)

    def test_reset_restores_frame_skip_after_failed_settling(self):
        env = self.make_env(steps_per_policy=3)
        # Force failure in the settling loop, after reset-time initialization.
        with patch.object(env, 'step', side_effect=RuntimeError('settling failed')):
            with self.assertRaisesRegex(RuntimeError, 'settling failed'):
                env.reset()
        self.assertEqual(env.steps_per_policy, 3)
        self.assertEqual(env.model.opt.timestep, .001)
        state, _ = env.reset()
        env.step(state)
        self.assertAlmostEqual(env.data.time, .503, places=10)

    def test_ratios_reuse_static_reference_and_follow_current_geometry(self):
        env = self.make_env()
        env.reset()
        refs = [a['points'] for a in env._assets]

        def moving_geometry_only(points, elements):
            if any(points is reference for reference in refs):
                self.fail('immutable reference volumes were recomputed in the stepping path')
            return signed_volumes(points, elements)

        expected = env._volume_ratios()
        with patch('smolvla_mujoco_bridge.softbody_environment.signed_volumes',
                   side_effect=moving_geometry_only):
            np.testing.assert_array_equal(env._volume_ratios(), expected)
            # Pure translation is physically valid and leaves element volumes invariant.
            env.data.flexvert_xpos[:] += np.array([.1, -.2, .3])
            translated = env._volume_ratios()
        np.testing.assert_allclose(translated, expected, rtol=1e-10, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
