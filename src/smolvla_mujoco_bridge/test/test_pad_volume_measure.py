"""Regression for the 2026-09-27 pad_compression root cause.

Validation episode seed-42/episode_49 (base seed 104, learner 42) ended in
pad_compression at t=8.434875 with right-pad tetra J=.0222. At that instant the
right pad touches only the table (no banana) and the 8-node map's det F is
>.87 everywhere: the collapse lives in sliver tetrahedron 35 (quality 1.1e-3),
not in the integrated deformation. The same recorded controls are replayed.
"""
import sys, unittest, unittest.mock
from pathlib import Path
import numpy as np
import mujoco
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'rl'), str(ROOT.parent/'gello_teleop')]
from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
from smolvla_mujoco_bridge.softbody_compression import TrilinearVolume, TrilinearCompression
from smolvla_mujoco_bridge.scene import DEFAULT_SCENE_PATH, DEFAULT_EXTERNAL_CAMERA_CALIBRATION
from banana_residual.core import model_limit_reason, VOLUME_LIMITS
FIXTURE = Path(__file__).parent/'data/pad_limit_s42_ep49_ctrl.npz'


def build(**kwargs):
    env = SoftBodyEnvironment(scene_xml=str(DEFAULT_SCENE_PATH),
                              external_camera_calibration=str(DEFAULT_EXTERNAL_CAMERA_CALIBRATION), **kwargs)
    env.steps_per_policy = 10
    split = env.volume_splits(); limits = VOLUME_LIMITS[env.volume_measure]
    env.validity_check = lambda r: model_limit_reason([x.min() for x in np.split(r, split)], limits)
    return env


def replay(env, ctrl):
    env.reset()
    for i, row in enumerate(ctrl):
        env.step(row)
        if env.model_limit:
            return i
    return None


class PadVolumeMeasureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FIXTURE) as z:
            cls.ctrl = z['applied_ctrl'].copy(); cls.recorded_t = z['recorded_sim_time'].copy()

    def test_rest_map_ratio_is_one_and_matches_collision_vertices(self):
        env = build(volume_measure='trilinear')
        try:
            env.reset()
            ratios = env._volume_ratios()
            self.assertEqual(len(ratios), env.volume_splits()[-1]+len(env._map_volumes[2].gradients))
            np.testing.assert_allclose(ratios, 1., atol=2e-3)
            for volume, asset in zip(env._map_volumes, (None, env._assets[1], env._assets[1])):
                fid = volume.flex_ids[0]; adr = env.model.flex_vertadr[fid]
                nodes = volume.nodes(env.model, env.data, fid)
                points = volume.asset['points']; t = (points-points.min(0))/volume.extent
                corners = np.array(list(np.ndindex(2, 2, 2)))
                w = np.prod(np.where(corners[None], t[:, None], 1-t[:, None]), axis=2)
                np.testing.assert_allclose(w@nodes, env.data.flexvert_xpos[adr:adr+len(points)], atol=1e-7)
        finally:
            env.close()

    def test_barrier_force_is_energy_gradient_and_momentum_free(self):
        env = build(volume_measure='trilinear')
        try:
            env.reset(); barrier = env._compression
            x = barrier.nodes(env.model, env.data, env._flex_ids[2]).copy()
            x[:4] += .55*(x[4:]-x[:4])+np.random.default_rng(0).normal(0, 1e-4, (4, 3))
            energy, force, j = barrier.energy_forces(x)
            self.assertGreater(energy, 0); self.assertLess(j.min(), .5)
            numeric = np.zeros_like(x); h = 1e-7
            for n in range(8):
                for k in range(3):
                    plus, minus = x.copy(), x.copy(); plus[n, k] += h; minus[n, k] -= h
                    numeric[n, k] = -(barrier.energy_forces(plus)[0]-barrier.energy_forces(minus)[0])/(2*h)
            np.testing.assert_allclose(force, numeric, rtol=1e-6, atol=1e-9*np.abs(force).max())
            np.testing.assert_allclose(force.sum(0), 0, atol=1e-10*np.abs(force).max())
            rest = barrier.nodes(env.model, env.data, env._flex_ids[2])
            self.assertEqual(barrier.energy_forces(rest)[0], 0.)
        finally:
            env.close()

    def test_recorded_episode_no_longer_ends_in_spurious_pad_compression(self):
        # Red on the legacy 'tetra' measure: terminates at the recorded time.
        legacy = build()
        try:
            end = replay(legacy, self.ctrl)
            self.assertEqual(legacy.model_limit, 'pad_compression')
            self.assertEqual(end, len(self.ctrl)-1)
            self.assertAlmostEqual(legacy.data.time, self.recorded_t[-1], places=9)
        finally:
            legacy.close()
        env = build(volume_measure='trilinear')
        try:
            self.assertIsNone(replay(env, self.ctrl))
            self.assertTrue(env._healthy)
            map_min = [x.min() for x in np.split(env._volume_ratios(), env.volume_splits())]
            self.assertGreater(min(map_min[1:]), .8)   # real pad state: ~10% compression
            self.assertGreater(map_min[0], .5)
        finally:
            env.close()

    def test_trilinear_mode_still_stops_on_real_map_compression(self):
        env = build(volume_measure='trilinear')
        try:
            env.reset()
            ratios = env._volume_ratios(); split = env.volume_splits()
            self.assertIsNone(model_limit_reason([x.min() for x in np.split(ratios, split)], VOLUME_LIMITS['trilinear']))
            crushed = ratios.copy(); crushed[split[1]] = .49
            self.assertEqual(model_limit_reason([x.min() for x in np.split(crushed, split)],
                                                VOLUME_LIMITS['trilinear']), 'pad_compression')
        finally:
            env.close()

    def test_surface_fold_is_detected_and_stops_stepping(self):
        env = build(volume_measure='trilinear')
        try:
            env.reset()
            volume = env._map_volumes[2]; fid = volume.flex_ids[0]; adr = env.model.flex_vertadr[fid]
            nodes = volume.nodes(env.model, env.data, fid)
            vertices = env.data.flexvert_xpos[adr:adr+volume.n_points].copy()
            self.assertGreater(volume.surface_alignment(nodes, vertices).min(), 0)
            face = volume.boundary[0]
            folded = vertices.copy()
            folded[[face[1], face[2]]] = folded[[face[2], face[1]]]  # reverses this triangle
            self.assertLess(volume.surface_alignment(nodes, folded)[0], 0)
            with unittest.mock.patch.object(type(volume), 'folded_surface', return_value=True):
                with self.assertRaisesRegex(RuntimeError, 'collision surface fold in (banana|left_pad|right_pad)'):
                    env.step(env.get_smolvla_state())
            self.assertFalse(env._healthy)
        finally:
            env.close()

    def test_default_measure_and_replay_config_are_unchanged(self):
        env = build()
        try:
            self.assertEqual(env.volume_measure, 'tetra')
            self.assertIsNone(env._map_volumes)
            self.assertEqual(len(env._volume_ratios()), sum(len(a['elements']) for a in env._assets))
            self.assertEqual(env._replay_config['volume_measure'], 'tetra')
            with self.assertRaises(ValueError):
                build(volume_measure='voxel')
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
