"""Full robot path: physical flexes, no fruit attachment, bridge contracts."""
import unittest
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GELLO = ROOT.parent / 'gello_teleop'

@unittest.skipUnless(hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE'), 'requires MuJoCo 3.13')
class SoftRobotTests(unittest.TestCase):
    def make_env(self, **kwargs):
        import sys
        sys.path.insert(0, str(GELLO))
        from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
        return SoftBodyEnvironment(scene_xml=GELLO / 'scenes/scene_desktop_fruit_pick_place.xml',
                                   external_camera_calibration=GELLO / 'calibration/external_20260729/calibration_result.json', **kwargs)

    def test_real_soft_bodies_replace_rigid_surfaces(self):
        env = self.make_env()
        try:
            m = env.model
            self.assertEqual(m.nflex, 3)
            self.assertEqual(m.nmocap, 0)
            self.assertEqual(m.nskin, 1)
            for name in ('banana_free',):
                self.assertEqual(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name), -1)
            for name in ('banana_collision', 'banana_left', 'ag95_left_pad_collision', 'ag95_right_pad_visual'):
                self.assertEqual(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name), -1)
            self.assertEqual(m.body_parentid[m.body('ag95_base_link').id], m.body('wrist_3_link').id)
            self.assertEqual(m.opt.integrator, mujoco.mjtIntegrator.mjINT_DISCRETE)
            self.assertEqual(m.opt.impratio, 10)
            self.assertEqual(m.opt.timestep, .001)
            for name in ('left_pad', 'right_pad'):
                fid=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name)
                bids=m.flex_nodebodyid[m.flex_nodeadr[fid]:m.flex_nodeadr[fid]+8]
                self.assertAlmostEqual(m.body_mass[bids[:4]].sum() + m.body_mass[m.body('ag95_' + name.split('_')[0] + '_finger_pad').id], .008)
                self.assertTrue(np.all(m.body_parentid[bids[:4]] == 0))
                self.assertTrue(np.all(m.body_dofnum[bids[4:]] > 0))
        finally:
            env.close()

    def test_reset_step_rotation_and_actual_gripper_feedback(self):
        env = self.make_env()
        try:
            env.reset()
            initial=env.get_smolvla_state().copy()
            self.assertEqual(initial.shape, (7,))
            t=env.data.time
            action=initial.copy();action[5]+=.15
            for _ in range(100): env.step(action)
            self.assertAlmostEqual(env.data.time-t, 1., places=7)
            self.assertGreater(env.get_smolvla_state()[5]-initial[5], .05)
            action[-1]=1
            env.step(action)
            self.assertLess(env.get_smolvla_state()[-1], .95)
            for _ in range(100):env.step(action)
            self.assertTrue(np.isfinite(env.data.qpos).all())
            self.assertFalse(np.any(env.data.warning.number))
            env.reset()
            np.testing.assert_allclose(env.get_smolvla_state(), initial, atol=1e-5)
        finally:
            env.close()

    def test_rigid_rotation_does_not_create_elastic_strain(self):
        env = self.make_env()
        try:
            from smolvla_mujoco_bridge.softbody_environment import HOME
            for scale in (0., .5, .99, 1., 1.01):
                mujoco.mj_resetData(env.model, env.data)
                env.data.qpos[env.arm_qpos_addrs] = HOME * scale
                env._place_pad_nodes_at_rest()
                mujoco.mj_forward(env.model, env.data)
                self.assertLess(np.max(np.abs(env.data.qfrc_spring)), 1e-6,
                                f'undeformed pads under rigid rotation, scale={scale}')
        finally:
            env.close()

    def test_step_refreshes_geometry_without_second_dynamics_solve(self):
        from unittest.mock import patch
        env = self.make_env()
        try:
            env.reset()
            action = env.get_smolvla_state(); action[5] += .1
            with patch.object(mujoco, 'mj_forward', wraps=mujoco.mj_forward) as forward:
                env.step(action)
                self.assertEqual(forward.call_count, 0)
            reference = mujoco.MjData(env.model)
            mujoco.mj_copyData(reference, env.model, env.data)
            mujoco.mj_forward(env.model, reference)
            for name in ('flexvert_xpos', 'geom_xpos', 'cam_xpos', 'cam_xmat'):
                np.testing.assert_allclose(getattr(env.data, name), getattr(reference, name), atol=1e-12)
        finally:
            env.close()

    def test_failure_saves_replay_state_and_stays_stopped(self):
        import os, tempfile
        from unittest.mock import patch
        env = self.make_env()
        try:
            env.reset()
            action = env.get_smolvla_state()
            before = env.data.time
            with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'SMOLVLA_SOFTBODY_FAILURE_DIR': folder}):
                # Inject at the health-check boundary: reference volumes are now
                # cached, so corrupting both reference and current determinants
                # no longer isolates the snapshot/stop behavior tested here.
                with patch.object(env, '_check', side_effect=RuntimeError(
                        'soft scene tetrahedral inversion in banana (injected)')):
                    with self.assertRaisesRegex(RuntimeError, 'banana.*snapshot='):
                        env.step(action)
                files = list(Path(folder).glob('*.npz'))
                self.assertEqual(len(files), 1)
                with np.load(files[0]) as saved:
                    restored = mujoco.MjData(env.model)
                    mujoco.mj_setState(env.model, restored, saved['before'], mujoco.mjtState.mjSTATE_INTEGRATION)
                    self.assertAlmostEqual(restored.time, before)
                    np.testing.assert_array_equal(saved['action'], action)
                with self.assertRaisesRegex(RuntimeError, 'reset required'):
                    env.step(action)
        finally:
            env.close()

    def test_mount_filter_preserves_external_and_rigid_collisions(self):
        from smolvla_mujoco_bridge.softbody_scene_model import filter_pad_mount_contacts
        env = self.make_env(pad_internal_contact_filter=False)
        try:
            m = env.model
            before = ((m.geom_contype[:,None] & m.geom_conaffinity[None,:]) |
                      (m.geom_conaffinity[:,None] & m.geom_contype[None,:])) != 0
            filter_pad_mount_contacts(m)
            after = ((m.geom_contype[:,None] & m.geom_conaffinity[None,:]) |
                     (m.geom_conaffinity[:,None] & m.geom_contype[None,:])) != 0
            np.testing.assert_array_equal(before, after)
            for side, fid in zip(('left','right'), env._flex_ids[1:]):
                other = 'right' if side == 'left' else 'left'
                for name, expected in [(f'ag95_{side}_finger_collision',False),
                                       (f'ag95_{side}_inner_collision',False),
                                       (f'ag95_{other}_finger_collision',True),('table_top',True)]:
                    gid=m.geom(name).id
                    self.assertEqual(bool((m.flex_contype[fid]&m.geom_conaffinity[gid]) |
                                          (m.flex_conaffinity[fid]&m.geom_contype[gid])),expected,name)
                banana=env._flex_ids[0]
                self.assertTrue((m.flex_contype[fid]&m.flex_conaffinity[banana]) |
                                (m.flex_conaffinity[fid]&m.flex_contype[banana]))
            env.reset()
            env.data.qfrc_applied[0] = .01
            env.step(env.get_smolvla_state())
            self.assertEqual(env.data.qfrc_applied[0], .01)
        finally:
            env.close()

    def test_actual_policy_failure_survives_with_contact_and_material_fix(self):
        import json
        from smolvla_mujoco_bridge.softbody_mesh import signed_volumes
        with np.load(ROOT / 'docs/softbody-policy-inversion-20260918.npz') as snapshot:
            metadata=json.loads(str(snapshot['metadata']))
            before=snapshot['before'].copy();action=snapshot['action'].copy()
        env=self.make_env()
        try:
            mujoco.mj_setState(env.model,env.data,before,metadata['state_spec'])
            mujoco.mj_forward(env.model,env.data)
            for _ in range(200):env.step(action)
            self.assertFalse(np.any(env.data.warning.number))
            for fid,asset in zip(env._flex_ids[1:],env._assets[1:]):
                start=env.model.flex_vertadr[fid]
                ratios=signed_volumes(env.data.flexvert_xpos[start:start+len(asset['points'])],asset['elements']) / signed_volumes(asset['points'],asset['elements'])
                self.assertGreater(ratios.min(), .3)
        finally:
            env.close()

    def test_pad_still_generates_real_table_contacts(self):
        from smolvla_mujoco_bridge.softbody_environment import HOME
        env=self.make_env()
        try:
            m,d=env.model,env.data
            d.qpos[env.arm_qpos_addrs]=HOME;env._place_pad_nodes_at_rest()
            mujoco.mj_fwdKinematics(m,d)
            fid=env._flex_ids[2];start=m.flex_vertadr[fid]
            bottom=d.flexvert_xpos[start:start+m.flex_vertnum[fid],2].min()
            m.body_pos[m.body('base').id,2]-=bottom-.615+.001
            env._place_pad_nodes_at_rest();mujoco.mj_fwdKinematics(m,d);mujoco.mj_collision(m,d)
            table=m.geom('table_top').id
            self.assertTrue(any(fid in c.flex and table in c.geom for c in d.contact))
            excluded={m.geom('ag95_right_finger_collision').id,m.geom('ag95_right_inner_collision').id}
            self.assertFalse(any(fid in c.flex and any(g in excluded for g in c.geom) for c in d.contact))
        finally:env.close()

    def test_compression_reaction_matches_robot_virtual_work(self):
        from smolvla_mujoco_bridge.softbody_compression import compression_energy_forces
        from smolvla_mujoco_bridge.softbody_environment import HOME
        env=self.make_env()
        try:
            m,d=env.model,env.data;d.qpos[env.arm_qpos_addrs]=HOME
            env._place_pad_nodes_at_rest();mujoco.mj_fwdKinematics(m,d)
            fid=env._flex_ids[1];frame=m.body('ag95_left_finger_pad').id
            points=env._assets[1]['points'];low=points.min(0);high=points.max(0)
            controls=low+np.array(list(np.ndindex(2,2,2)))*(high-low)
            controls[:4,0]=high[0]-.3*(high[0]-low[0]);addresses=[]
            for i,bid in enumerate(m.flex_nodebodyid[m.flex_nodeadr[fid]:m.flex_nodeadr[fid]+4]):
                adr=m.jnt_qposadr[m.body_jntadr[bid]];addresses.append(adr)
                d.qpos[adr:adr+3]=d.xpos[frame]+d.xmat[frame].reshape(3,3)@controls[i]-m.body_pos[bid]
            mujoco.mj_fwdKinematics(m,d);force=env._compression.force(m,d).copy()
            def energy():
                mujoco.mj_fwdKinematics(m,d)
                total=0.
                for f in env._flex_ids[1:]:
                    adr=m.flex_vertadr[f]
                    total+=compression_energy_forces(d.flexvert_xpos[adr:adr+len(points)],env._assets[1]['elements'],env._compression.reference,env._compression.bulk)[0]
                return total
            for adr in list(env.arm_qpos_addrs)+addresses:
                joint=int(np.where(m.jnt_qposadr==adr)[0][0]);dof=m.jnt_dofadr[joint]
                value=d.qpos[adr];eps=1e-7
                d.qpos[adr]=value+eps;plus=energy();d.qpos[adr]=value-eps;minus=energy();d.qpos[adr]=value
                self.assertAlmostEqual(force[dof],-(plus-minus)/(2*eps),delta=2e-4)
        finally:env.close()

    def test_deformed_banana_force_rotates_with_material(self):
        env = self.make_env()
        try:
            m, d = env.model, env.data
            fid = env._flex_ids[0]
            bids = m.flex_nodebodyid[m.flex_nodeadr[fid]:m.flex_nodeadr[fid]+8]
            addresses = [m.jnt_qposadr[m.body_jntadr[b]] for b in bids]
            dofs = [m.jnt_dofadr[m.body_jntadr[b]] for b in bids]
            mujoco.mj_forward(m, d)
            reference = d.xpos[bids].copy()
            center = reference.mean(axis=0)
            # Compression plus shear, then arbitrary-axis half-turns.
            strain = np.array([[.98, .015, 0], [0, 1.01, .01], [0, 0, .99]])
            deformed = (reference-center) @ strain.T
            initial_force = None
            for axis in (None, [1., 0., 0.], [1., 2., 3.]):
                if axis is None:
                    rotation = np.eye(3)
                else:
                    axis = np.asarray(axis); axis /= np.linalg.norm(axis)
                    rotation = 2*np.outer(axis, axis)-np.eye(3)
                for adr, delta in zip(addresses, deformed @ rotation.T + center-reference):
                    d.qpos[adr:adr+3] = delta
                mujoco.mj_forward(m, d)
                force = np.array([d.qfrc_spring[a:a+3] for a in dofs])
                if initial_force is None:
                    initial_force = force.copy()
                    self.assertGreater(np.linalg.norm(force), .01)
                else:
                    np.testing.assert_allclose(force, initial_force @ rotation.T, atol=1e-5, rtol=1e-5)
        finally:
            env.close()

    def test_textured_skin_tracks_deformed_collision_surface(self):
        env = self.make_env()
        try:
            fid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_FLEX, 'banana')
            start = env.model.flex_nodeadr[fid]
            body = env.model.flex_nodebodyid[start]
            address = env.model.jnt_qposadr[env.model.body_jntadr[body]]
            env.data.qpos[address + 2] += .002
            mujoco.mj_forward(env.model, env.data)
            scene = mujoco.MjvScene(env.model, maxgeom=5000)
            mujoco.mjv_updateScene(env.model, env.data, mujoco.MjvOption(), None,
                                  mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene)
            asset = env._assets[0]
            adr = env.model.flex_vertadr[fid]
            expected = env.data.flexvert_xpos[adr:adr + len(asset['points'])][asset['boundary']].reshape(-1, 3)
            np.testing.assert_allclose(scene.skinvert.reshape(-1, 3), expected, atol=2e-6)
        finally:
            env.close()

    def test_second_user_failure_adaptive_continuation(self):
        import json
        saved = np.load(ROOT / 'docs/softbody-policy-inversion-second-20260918.npz')
        meta = json.loads(str(saved['metadata']))
        env = self.make_env()
        try:
            mujoco.mj_setState(env.model, env.data, saved['before'], meta['state_spec'])
            mujoco.mj_forward(env.model, env.data)
            start = env.data.time
            for _ in range(200):
                env.step(saved['action'])
            self.assertAlmostEqual(env.data.time-start, 2., places=8)
            self.assertEqual(env.model.opt.timestep, .001)
            self.assertFalse(np.any(env.data.warning.number))
            self.assertGreater(env.rejected_substeps, 0)
        finally:
            env.close()

    def test_adaptive_budget_exhaustion_restores_state_and_stops(self):
        import tempfile, os
        from unittest.mock import patch
        env = self.make_env(adaptive_max_depth=0)
        try:
            env.reset()
            before = env.data.qpos.copy()
            velocity = env.data.qvel.copy()
            when = env.data.time
            env.data.qfrc_applied[0] = .012
            with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'SMOLVLA_SOFTBODY_FAILURE_DIR': folder}):
                with patch.object(env, '_volume_ratios', side_effect=[np.ones(3), np.full(3, .1)]):
                    with self.assertRaisesRegex(RuntimeError, 'adaptive substep limit'):
                        env.step(env.get_smolvla_state())
                self.assertEqual(len(list(Path(folder).glob('*.npz'))), 1)
            np.testing.assert_array_equal(env.data.qpos, before)
            np.testing.assert_array_equal(env.data.qvel, velocity)
            self.assertEqual(env.data.time, when)
            self.assertEqual(env.model.opt.timestep, .001)
            self.assertEqual(env.data.qfrc_applied[0], .012)
            self.assertFalse(env._healthy)
        finally:
            env.close()

    def test_second_half_failure_rolls_back_whole_interval(self):
        from unittest.mock import patch
        env = self.make_env(adaptive_max_depth=1)
        try:
            env.reset()
            before = env.data.qpos.copy()
            when = env.data.time
            # Root rejected; first half accepted; second half exhausts budget.
            ratios = [np.ones(3), np.full(3, .1), np.ones(3), np.ones(3),
                      np.ones(3), np.full(3, .1)]
            with patch.object(env, '_volume_ratios', side_effect=ratios):
                with self.assertRaisesRegex(RuntimeError, 'adaptive substep limit'):
                    env._integrate(.001)
            np.testing.assert_array_equal(env.data.qpos, before)
            self.assertEqual(env.data.time, when)
            self.assertEqual(env.model.opt.timestep, .001)
            self.assertEqual(env._rejected_trial[1]['depth'], 1)
            self.assertAlmostEqual(env._rejected_trial[1]['time'], when+.001)
        finally:
            env.close()
