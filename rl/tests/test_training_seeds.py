"""Seed split and validation contracts without starting a GPU physics worker."""
import copy
import sys
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'rl/tests')]
import train_residual_ppo as training
from test_env_contract import LocalEnv


class TrainingSeedContracts(unittest.TestCase):
    def prepare(self, cfg):
        self.assertTrue(callable(getattr(training, 'prepare_training_config', None)),
                        'training must validate seed partitions before starting physics')
        return training.prepare_training_config(cfg)

    def test_environment_and_validation_keys_do_not_reach_ppo(self):
        params, protocol = self.prepare(dict(task='test', total_timesteps=8, n_envs=1,
            max_episode_steps=1, residual_gain=.2, contact_guard=True, gamma=.99,
            gae_lambda=.95, seed=42, base_seed_pool=[0, 1],
            validation_base_seeds=[101, 102], final_holdout_base_seeds=[1001, 1002]))
        self.assertEqual(params, dict(gamma=.99, gae_lambda=.95, seed=42))
        self.assertEqual(protocol['training_base_seeds'], [0, 1])
        self.assertEqual(protocol['evaluation_base_seeds'], [101, 102])
        self.assertEqual(protocol['evaluation_mode'], 'held_out_base_seeds')

    def test_volume_measure_is_a_physics_protocol_not_a_ppo_argument(self):
        params, protocol = self.prepare(dict(gamma=.99, volume_measure='trilinear'))
        self.assertEqual(params, dict(gamma=.99))
        self.assertEqual(protocol['volume_measure'], 'trilinear')
        self.assertEqual(self.prepare({'gamma': .99})[1]['volume_measure'], 'tetra')
        with self.assertRaises(ValueError):
            self.prepare(dict(volume_measure='voxel'))
        for measure, reference in training.ZERO_BASELINE_REFERENCES.items():
            self.assertTrue((ROOT/reference).is_file(), f'{measure} zero-residual reference missing')

    def test_legacy_configuration_keeps_explicit_repeatability_check(self):
        _, protocol = self.prepare({'gamma': .99})
        self.assertEqual(protocol['training_base_seeds'], [0])
        self.assertEqual(protocol['evaluation_base_seeds'], [0, 0])
        self.assertEqual(protocol['evaluation_mode'], 'repeated_seed_determinism_check')

    def test_rejects_overlap_and_malformed_configured_pools(self):
        cases = [dict(base_seed_pool=[0, 1], validation_base_seeds=[1, 2]),
                 dict(validation_base_seeds=[0]),
                 dict(base_seed_pool=[0], final_holdout_base_seeds=[0]),
                 dict(base_seed_pool=[1], final_holdout_base_seeds=[0]),
                 dict(validation_base_seeds=[101], final_holdout_base_seeds=[101])]
        for key in ('base_seed_pool', 'validation_base_seeds', 'final_holdout_base_seeds'):
            cases.extend({key: value} for value in ([], [True], [1, 1], [-1], None))
        for cfg in cases:
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                self.prepare(cfg)

    def test_rejects_unsupported_number_of_environments(self):
        for count in (0, 2, True, 1.0, '1'):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.prepare({'n_envs': count})

    def test_validation_uses_exact_raw_resets_with_frozen_normalization(self):
        self.assertTrue(callable(getattr(training, 'evaluate_on_base_seeds', None)),
                        'held-out evaluation must reset the raw env explicitly')
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        env = LocalEnv()
        env.action_space = gym.spaces.Box(-1, 1, (7,), np.float32)
        env.observation_space = gym.spaces.Box(-np.inf, np.inf, (74,), np.float32)
        env.base_seed_pool = [0, 1]
        norm = VecNormalize(DummyVecEnv([lambda: env]), norm_reward=False)
        norm.training = False
        norm.obs_rms.mean[:] = 1
        norm.obs_rms.var[:] = 4
        before = copy.deepcopy(norm.obs_rms)

        class Policy:
            def predict(self, obs, deterministic):
                # Reset state[0] is zero; (0 - 1) / sqrt(4) is -0.5.
                np.testing.assert_allclose(obs[0, 0], -.5)
                return np.zeros((1, 7), np.float32), None

        rows = training.evaluate_on_base_seeds(env, norm, Policy(), [101, 102])
        self.assertEqual([row['base_seed'] for row in rows], [101, 102])
        self.assertEqual(env.episode, 2, 'each validation seed should be reset exactly once')
        self.assertEqual([row['steps'] for row in rows], [1, 1])
        self.assertEqual(norm.obs_rms.count, before.count)
        np.testing.assert_array_equal(norm.obs_rms.mean, before.mean)
        np.testing.assert_array_equal(norm.obs_rms.var, before.var)
        norm.close()


if __name__ == '__main__':
    unittest.main()
