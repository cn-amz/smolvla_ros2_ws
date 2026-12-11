"""Regress missing mount velocity without changing friction/materials."""
import unittest
import mujoco
import numpy as np
from smolvla_mujoco_bridge.softbody_grasp_fixture import build_grasp_fixture, contact_report


class MountMotionTests(unittest.TestCase):
    def test_welds_only_connect_targets_to_pad_mounts(self):
        model = build_grasp_fixture(mount_mode='welded', integrator='discrete' if hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE') else 'implicitfast', solver='CG')
        self.assertEqual(model.nflex, 3)
        self.assertEqual(model.ngeom, 1)
        self.assertEqual(model.neq, 2)
        self.assertEqual(model.nv, 54)
        self.assertAlmostEqual(model.body_mass.sum(), .136)
        pairs = {(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(a)),
                  mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(b)))
                 for a, b in zip(model.eq_obj1id, model.eq_obj2id)}
        self.assertEqual(pairs, {(s + '_pad_target', s + '_pad_mount')
                                for s in ('left', 'right')})

    @unittest.skipUnless(hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE'), 'requires MuJoCo 3.13')
    def test_moving_mount_has_velocity_in_physics(self):
        model = build_grasp_fixture(mount_mode='welded', integrator='discrete', solver='CG')
        data = mujoco.MjData(model)
        initial = data.mocap_pos.copy()
        for i in range(200):
            data.mocap_pos[:] = initial + [0, 0, i * .001 * .05]
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        velocity = np.zeros(6)
        for side in ('left', 'right'):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, side + '_pad_mount')
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, velocity, 0)
            self.assertAlmostEqual(velocity[5], .05, delta=.002)
            np.testing.assert_allclose(data.xpos[bid], data.mocap_pos[0 if side == 'left' else 1], atol=.0003)  # 2 ms weld time constant gives about 0.2 mm lag

    def test_table_world_force_points_up_and_matches_weight(self):
        model = build_grasp_fixture(integrator='discrete' if hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE') else 'implicitfast', solver='CG')
        data = mujoco.MjData(model)
        for _ in range(300):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        report = contact_report(model, data)
        self.assertIn('other_support_force_world_N', report)
        self.assertAlmostEqual(report['other_support_force_world_N'][2], .12 * 9.81, delta=.01)
        self.assertEqual(report['pad_upward_N'], 0.)

    @unittest.skipUnless(hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE'), 'requires MuJoCo 3.13')
    def test_flex_contact_forces_match_generalized_banana_force(self):
        model = build_grasp_fixture(integrator='discrete', solver='CG')
        data = mujoco.MjData(model)
        initial = data.mocap_pos.copy()
        for i in range(1900):
            closure = np.clip(i * .001 - .5, 0, 1) * .009
            data.mocap_pos[:] = initial
            data.mocap_pos[:, 1] += [-closure, closure]
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        report = contact_report(model, data)
        self.assertIn('left_force_world_N', report)
        total = sum(np.array(report[k + '_force_world_N']) for k in ('left', 'right', 'other_support'))
        # The first eight banana controls have XYZ slide DOFs. Summing their
        # constraint forces gives virtual work for a uniform world translation.
        np.testing.assert_allclose(total, data.qfrc_constraint[:24].reshape(8, 3).sum(axis=0), atol=1e-8)
        self.assertLess(report['left_force_world_N'][1], 0)
        self.assertGreater(report['right_force_world_N'][1], 0)

    @unittest.skipUnless(hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE'), 'requires MuJoCo 3.13')
    def test_offline_lift_hold_release_passes_all_gates(self):
        import argparse
        import runpy
        from pathlib import Path
        workspace = Path(__file__).resolve().parents[3]
        probe = runpy.run_path(str(workspace / 'scripts/probe_softbody_grasp.py'))['probe']
        result = probe(argparse.Namespace(
            output=Path('/tmp/not-written-grasp-regression.json'),
            jacobian='sparse', integrator='discrete', solver='CG', closure_m=.009,
            mount_mode='welded', impratio=10., weld_impedance=.9999, lift_profile='smooth'))
        self.assertEqual(result['status'], 'passed', (result['metrics'], result.get('failure')))
        self.assertEqual(result['completed_steps'], 7000)
        self.assertAlmostEqual(result['trace'][-1]['time_s'], 7.)
        self.assertLess(result['trace'][-1]['left_normal_N'], .01)
        self.assertLess(result['trace'][-1]['right_normal_N'], .01)
        self.assertTrue(all(v > 0 for v in result['min_volume_ratios']))
        hold = [r for r in result['trace'] if 3.001 <= r['time_s'] < 5.]
        self.assertGreater(len(hold), 190)
        self.assertAlmostEqual(np.mean([r['pad_upward_N'] for r in hold]), .12 * 9.81, delta=.03)
