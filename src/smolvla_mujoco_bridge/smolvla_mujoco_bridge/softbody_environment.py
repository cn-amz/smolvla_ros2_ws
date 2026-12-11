"""Physical soft scene adapter. No legacy fruit state, reward, or attachment path."""
import hashlib
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from .contracts import validate_action
from .softbody_scene_model import build_soft_robot_model
from .softbody_mesh import signed_volumes
from .softbody_model import load_asset, load_materials
from .softbody_compression import PadCompression, TrilinearCompression, TrilinearVolume

ARM_JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
              'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
ARM_ACTUATORS = ('shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3')
HOME = np.array([-np.pi / 2] * 4 + [np.pi / 2, 0.])


class SoftBodyEnvironment:
    def __init__(self, *, scene_xml, external_camera_calibration=None,
                 pad_sliding_friction=.8, render_mode=None, domain_randomization=False,
                 control_mode='smolvla_joint', steps_per_policy=10,
                 pad_compression_barrier=True, pad_internal_contact_filter=True,
                 adaptive_substeps=True, adaptive_max_depth=6,
                 banana_compression_barrier=True, volume_measure='tetra',
                 gravity_compensation='none', wrist_camera_convention='legacy'):
        if (isinstance(steps_per_policy, (bool, np.bool_)) or
                not isinstance(steps_per_policy, (int, np.integer)) or steps_per_policy <= 0):
            raise ValueError('steps_per_policy must be a positive integer')
        # Volume ratio J used by the compression barrier, adaptive rejection,
        # inversion check and model-validity callback. 'tetra' (default) keeps
        # the legacy straight-sided collision tetrahedra and reproduces all
        # evidence before 2026-09-27. 'trilinear' measures det F of the 8-node
        # map, the only deformation DOFs MuJoCo integrates; sliver collision
        # tetrahedra then no longer masquerade as material collapse.
        if volume_measure not in ('tetra', 'trilinear'):
            raise ValueError("volume_measure must be 'tetra' or 'trilinear'")
        self.volume_measure = volume_measure
        if gravity_compensation not in ('none', 'arm_bias'):
            raise ValueError("gravity_compensation must be 'none' or 'arm_bias'")
        self.gravity_compensation = gravity_compensation
        if wrist_camera_convention not in ('legacy', 'opencv'):
            raise ValueError("wrist_camera_convention must be 'legacy' or 'opencv'")
        self.wrist_camera_convention = wrist_camera_convention
        if domain_randomization:
            raise ValueError('ycb_soft currently requires domain_randomization=false')
        if control_mode != 'smolvla_joint':
            raise ValueError('ycb_soft requires smolvla_joint control')
        self.model, self.layout_metadata = build_soft_robot_model(
            scene_xml, calibration=external_camera_calibration, pad_sliding_friction=pad_sliding_friction,
            pad_internal_contact_filter=pad_internal_contact_filter)
        if wrist_camera_convention == 'opencv':
            # The inherited wrist mount uses Park @ Ry(pi). MuJoCo renders
            # along -Z with +Y up, so OpenCV optics require Park @ Rx(pi).
            # Roll only the render camera about its local Z; do not move the
            # camera body/site, its mass, the flange, or any collision shape.
            camera = self.model.camera('d435i_rgb_camera').id
            corrected = np.empty(4)
            mujoco.mju_mulQuat(corrected, self.model.cam_quat[camera],
                              np.array([0., 0., 0., 1.]))
            self.model.cam_quat[camera] = corrected
        self.data = mujoco.MjData(self.model)
        self.arm_joint_ids = [self.model.joint(n).id for n in ARM_JOINTS]
        self.arm_qpos_addrs = self.model.jnt_qposadr[self.arm_joint_ids]
        self.arm_dof_addrs = self.model.jnt_dofadr[self.arm_joint_ids]
        if gravity_compensation == 'arm_bias' and self.model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4:
            raise ValueError('arm_bias split stepping does not support RK4')
        self.arm_actuator_ids = [self.model.actuator(n).id for n in ARM_ACTUATORS]
        self.gripper_actuator_id = self.model.actuator('gripper_fingers').id
        self.gripper_address = self.model.jnt_qposadr[self.model.joint('ag95_left_outer_knuckle_joint').id]
        self.steps_per_policy = int(steps_per_policy)
        self.render_mode, self.viewer = render_mode, None
        self._assets = [load_asset(n) for n in ('banana', 'pad', 'pad')]
        # Rest geometry is immutable for this environment. Preserve the original
        # volume calculation, but avoid repeating it for every integration trial.
        self._reference_volumes = tuple(signed_volumes(a['points'], a['elements'])
                                        for a in self._assets)
        self._flex_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_FLEX, n)
                          for n in ('banana', 'left_pad', 'right_pad')]
        barrier = TrilinearCompression if volume_measure == 'trilinear' else PadCompression
        self._compression = (barrier(self.model, self._flex_ids[1:], self._assets[1],
                                     load_materials()['pad']) if pad_compression_barrier else None)
        # The banana is rotated BEFORE its trilinear interpolation box is
        # constructed. Use the compiled rest vertices, not unrotated assets.
        rest = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, rest)
        start = self.model.flex_vertadr[self._flex_ids[0]]
        banana = dict(self._assets[0])
        banana['points'] = rest.flexvert_xpos[start:start+len(banana['points'])].copy()
        self._banana_compression = (barrier(self.model, self._flex_ids[:1], banana, load_materials()['banana'])
                                    if banana_compression_barrier else None)
        self._map_volumes = None
        if volume_measure == 'trilinear':
            self._map_volumes = (TrilinearVolume(self._flex_ids[:1], banana),
                                 TrilinearVolume(self._flex_ids[1:2], self._assets[1]),
                                 TrilinearVolume(self._flex_ids[2:], self._assets[1]))
        self._healthy = True
        # Optional task envelope checked only on accepted, healthy substeps.
        self.validity_check = None
        self.model_limit = None
        self.adaptive_substeps = bool(adaptive_substeps)
        self.adaptive_max_depth = int(adaptive_max_depth)
        if not 0 <= self.adaptive_max_depth <= 6:
            raise ValueError("adaptive_max_depth must be between 0 and 6")
        self.rejected_substeps = 0
        self._checkpoints = {}
        self._rejected_trial = None
        self._replay_config = dict(scene_xml=str(scene_xml),
            external_camera_calibration=str(external_camera_calibration) if external_camera_calibration is not None else None,
            pad_sliding_friction=float(pad_sliding_friction),
            pad_internal_contact_filter=bool(pad_internal_contact_filter),
            pad_compression_barrier=bool(pad_compression_barrier),
            banana_compression_barrier=bool(banana_compression_barrier),
            volume_measure=volume_measure,
            gravity_compensation=gravity_compensation,
            wrist_camera_convention=wrist_camera_convention,
            steps_per_policy=self.steps_per_policy,
            adaptive_substeps=self.adaptive_substeps, adaptive_max_depth=self.adaptive_max_depth)
        self._state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self._before_step = np.empty(mujoco.mj_stateSize(self.model, self._state_spec))

    def _save_failure(self, action, reason):
        folder = Path(os.environ.get('SMOLVLA_SOFTBODY_FAILURE_DIR',
                      str(Path.home() / '.ros' / 'softbody_failures')))
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'failure-{time.time_ns()}-{os.getpid()}.npz'
        failed = np.empty_like(self._before_step)
        mujoco.mj_getState(self.model, self.data, failed, self._state_spec)
        library = Path(mujoco.__file__).parent / f'libmujoco.so.{mujoco.__version__}'
        # Bridge adapters may override frame skip after construction. A failure
        # replay must use the interval that was actually attempted.
        replay_config = dict(self._replay_config, steps_per_policy=self.steps_per_policy)
        metadata = dict(library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(), config=replay_config, reason=reason, mujoco=mujoco.__version__,
                        time=float(self.data.time), state_spec=int(self._state_spec),
                        flex_names=[mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_FLEX, i) for i in self._flex_ids])
        extra = {}
        if self._rejected_trial is not None:
            rejected, details = self._rejected_trial
            extra['rejected_trial'] = rejected
            metadata['rejected_trial'] = details
        np.savez_compressed(path, before=self._before_step, failed=failed, action=action, **extra,
                            metadata=np.array(json.dumps(metadata)))
        return path

    def _place_pad_nodes_at_rest(self):
        # Reset-time initialization only; never constrain or teleport free nodes
        # during normal stepping. Rear nodes follow actual articulated fingers.
        mujoco.mj_kinematics(self.model, self.data)
        points = self._assets[1]['points']
        low, high = points.min(axis=0), points.max(axis=0)
        controls = low + np.array(list(np.ndindex(2, 2, 2))) * (high - low)
        for side, fid in zip(('left', 'right'), self._flex_ids[1:]):
            frame = self.model.body(f'ag95_{side}_finger_pad').id
            start = self.model.flex_nodeadr[fid]
            for i, bid in enumerate(self.model.flex_nodebodyid[start:start + 4]):
                joint = self.model.body_jntadr[bid]
                adr = self.model.jnt_qposadr[joint]
                position = self.data.xpos[frame] + self.data.xmat[frame].reshape(3, 3) @ controls[i]
                self.data.qpos[adr:adr + 3] = position - self.model.body_pos[bid]

    def _check(self, before):
        if (np.any(self.data.warning.number) or
                abs(self.data.time - before - self.model.opt.timestep) > 1e-9 or
                not all(np.isfinite(a).all() for a in (self.data.qpos, self.data.qvel, self.data.qacc, self.data.flexvert_xpos))):
            self._healthy = False
            raise RuntimeError('soft scene non-finite state, physics warning or reset; stepping stopped')
        if self._map_volumes is not None:
            # Interior sliver tetrahedra may flatten or flip while the integrated
            # 8-node map is sound (their J is not a material state). Stop on the
            # physical invalidities instead: map inversion, or a folded
            # collision surface (deformed normal against cof(F) n0).
            for volume in self._map_volumes:
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_FLEX, volume.flex_ids[0])
                if np.min(volume.ratios(self.model, self.data)) <= 0:
                    self._healthy = False
                    raise RuntimeError(f'soft scene trilinear map inversion in {name} at t={self.data.time:.6f}; stepping stopped')
                if volume.folded_surface(self.model, self.data):
                    self._healthy = False
                    raise RuntimeError(f'soft scene collision surface fold in {name} at t={self.data.time:.6f}; stepping stopped')
            return
        for fid, asset in zip(self._flex_ids, self._assets):
            adr = self.model.flex_vertadr[fid]
            vertices = self.data.flexvert_xpos[adr:adr + len(asset['points'])]
            if np.min(signed_volumes(vertices, asset['elements'])) <= 0:
                self._healthy = False
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_FLEX, fid)
                raise RuntimeError(f'soft scene tetrahedral inversion in {name} (flex {fid}) at t={self.data.time:.6f}; stepping stopped')

    def reset(self, seed=None):
        mujoco.mj_resetData(self.model, self.data)
        self.model_limit = None
        self._healthy = True
        self.data.qpos[self.arm_qpos_addrs] = HOME
        self.data.ctrl[self.arm_actuator_ids] = HOME
        self.data.ctrl[self.gripper_actuator_id] = 0
        self._place_pad_nodes_at_rest()
        mujoco.mj_forward(self.model, self.data)
        if np.max(np.abs(self.data.qfrc_spring)) > 1e-6:
            self._healthy = False
            raise RuntimeError('undeformed soft pads have nonzero elastic force at HOME; '
                               'use the patched .venv-mujoco313 runtime (180-degree rotation fix)')
        # Preserve the original 0.5 s settling trajectory (50 x 10 x 1 ms),
        # independently of the caller's control interval, including on failure.
        requested_steps = self.steps_per_policy
        try:
            self.steps_per_policy = 10
            for _ in range(50):
                self.step(np.r_[HOME, 0.])
        finally:
            self.steps_per_policy = requested_steps
        return self.get_smolvla_state(), {'layout': self.layout_metadata, 'banana_model': 'ycb_soft'}

    def get_smolvla_state(self):
        return np.r_[self.data.qpos[self.arm_qpos_addrs],
                     np.clip(self.data.qpos[self.gripper_address] / .93, 0, 1)].astype(np.float32)

    def step(self, action):
        if self.model_limit is not None:
            raise RuntimeError('soft scene model validity episode ended; reset required')
        if not self._healthy:
            raise RuntimeError('soft scene stopped after physics failure; reset required')
        action = validate_action(action)
        self._rejected_trial = None
        mujoco.mj_getState(self.model, self.data, self._before_step, self._state_spec)
        limits = self.model.jnt_range[self.arm_joint_ids]
        self.data.ctrl[self.arm_actuator_ids] = np.clip(action[:6], limits[:, 0], limits[:, 1])
        self.data.ctrl[self.gripper_actuator_id] = 255. * action[6]
        try:
            for _ in range(self.steps_per_policy):
                if self._integrate(self.model.opt.timestep):
                    break
        except RuntimeError as error:
            self._healthy = False
            try:
                path = self._save_failure(action, str(error))
            except OSError as save_error:
                raise RuntimeError(f'{error}; snapshot write failed: {save_error}') from error
            raise RuntimeError(f'{error}; snapshot={path}') from error

    def _volume_ratios(self):
        if self._map_volumes is not None:
            return np.concatenate([v.ratios(self.model, self.data) for v in self._map_volumes])
        return self._tetra_volume_ratios()

    def volume_splits(self):
        """Boundaries between banana/left/right entries of _volume_ratios()."""
        if self._map_volumes is not None:
            return np.cumsum([len(v.gradients) for v in self._map_volumes])[:-1]
        return np.cumsum([len(a['elements']) for a in self._assets])[:-1]

    def _tetra_volume_ratios(self):
        return np.concatenate([
            signed_volumes(self.data.flexvert_xpos[
                self.model.flex_vertadr[fid]:self.model.flex_vertadr[fid]+len(asset['points'])],
                asset['elements']) / reference
            for fid, asset, reference in zip(self._flex_ids, self._assets, self._reference_volumes)])

    def _integrate(self, dt, depth=0):
        # Reject numerical trial steps, never project or clamp physical positions.
        # Full MjData copies retain solver history, warnings and applied forces.
        m, d = self.model, self.data
        previous_dt = m.opt.timestep
        before = d.time
        checkpoint = None
        if self.adaptive_substeps:
            checkpoint = self._checkpoints.get(depth)
            if checkpoint is None:
                checkpoint = self._checkpoints[depth] = mujoco.MjData(m)
            mujoco.mj_copyData(checkpoint, m, d)
            volumes = self._volume_ratios()
        try:
            m.opt.timestep = dt
            original_forces = d.qfrc_applied.copy()
            try:
                if self.gravity_compensation == 'arm_bias':
                    # Refresh bias at the CURRENT (possibly retried) state.
                    # Ideal joint torque feedforward includes gravity and
                    # velocity bias of the articulated robot/tool. Never apply
                    # it to gripper, pad or banana DOFs or alter their gravity.
                    mujoco.mj_step1(m, d)
                    d.qfrc_applied[self.arm_dof_addrs] += d.qfrc_bias[self.arm_dof_addrs]
                if self._compression is not None:
                    d.qfrc_applied[:] += self._compression.force(m, d)
                if self._banana_compression is not None:
                    d.qfrc_applied[:] += self._banana_compression.force(m, d)
                if self.gravity_compensation == 'arm_bias':
                    mujoco.mj_step2(m, d)
                else:
                    mujoco.mj_step(m, d)
            finally:
                d.qfrc_applied[:] = original_forces
            mujoco.mj_fwdKinematics(m, d)
            if (np.any(d.warning.number) or
                    not all(np.isfinite(a).all() for a in (d.qpos, d.qvel, d.qacc, d.flexvert_xpos)) or
                    abs(d.time-before-dt) > 1e-9):
                self._check(before)
            if checkpoint is not None:
                after = self._volume_ratios()
                # Bound compression change as well as sign: a barely positive
                # trial can produce an unresolvable pressure spike next step.
                if np.any(after < .5 * volumes):
                    self.rejected_substeps += 1
                    if depth >= self.adaptive_max_depth:
                        raise RuntimeError(f'soft scene adaptive substep limit reached at t={before:.9f} '
                                           f'dt={dt:.9g} rejected_min_ratio={after.min():.9g}; stepping stopped')
                    mujoco.mj_copyData(d, m, checkpoint)
                    if self._integrate(dt / 2, depth + 1):
                        return True
                    return self._integrate(dt / 2, depth + 1)
            self._check(before)
            if self.validity_check is not None:
                self.model_limit = self.validity_check(after if checkpoint is not None else self._volume_ratios())
            return self.model_limit is not None
        except RuntimeError:
            if self._rejected_trial is None:
                rejected = np.empty_like(self._before_step)
                mujoco.mj_getState(m, d, rejected, self._state_spec)
                self._rejected_trial = (rejected, dict(dt=dt, depth=depth,
                    time=float(d.time), warnings=d.warning.number.tolist()))
            if checkpoint is not None:
                mujoco.mj_copyData(d, m, checkpoint)
            raise
        finally:
            m.opt.timestep = previous_dt

    def render(self):
        if self.render_mode == 'human':
            import mujoco.viewer
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            if self.viewer.is_running():
                self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
