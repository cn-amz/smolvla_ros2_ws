"""ROS-local gripper corrections; leave the shared planning environment intact."""
import numpy as np
import mujoco

from planning.pick_place_env import PickPlaceEnv


class FeedbackPickPlaceEnv(PickPlaceEnv):
    def __init__(self, *args, banana_model='capsule', pad_sliding_friction=.8, **kwargs):
        self.pad_sliding_friction = float(pad_sliding_friction)
        if not np.isfinite(self.pad_sliding_friction) or self.pad_sliding_friction < 0:
            raise ValueError('pad_sliding_friction must be finite and nonnegative')
        self._physical_step = False
        from .banana_scene import banana_scene_path
        with banana_scene_path(kwargs['scene_xml'], banana_model) as scene_xml:
            super().__init__(*args, **dict(kwargs, scene_xml=scene_xml))
        # MjModel's exclusion array has fixed size. Replace only banana/AG95
        # entries with duplicates of an existing, unrelated exclusion and
        # retain the sorted signatures required by collision detection.
        banana = self.model.body('banana').id
        signatures = self.model.exclude_signature
        targets = []
        for index, signature in enumerate(signatures):
            first, second = int(signature) >> 16, int(signature) & 0xffff
            if banana not in (first, second):
                continue
            other = second if first == banana else first
            if self.model.body(other).name.startswith('ag95_'):
                targets.append(index)
        retained = [int(s) for i, s in enumerate(signatures) if i not in targets]
        if targets and not retained:
            raise ValueError('cannot preserve unrelated collision exclusions')
        for index in targets:
            signatures[index] = retained[0]
        signatures[:] = np.sort(signatures)
        # 4 ms contact time constant for the 2 ms physics step; retain soft
        # contact rather than projecting geometry out of collision by hand.
        for gid in range(self.model.ngeom):
            if self.model.geom(gid).name.startswith(('banana', 'ag95_')):
                self.model.geom_solref[gid] = [.004, 1.]
                self.model.geom_solimp[gid, :3] = [.95, .99, .001]
        # Simulation-only torque cap, not an AG95 hardware force calibration.
        self.model.actuator_forcerange[self.gripper_actuator_id] = [-2., 2.]
        # The source general actuator supplies biasprm but leaves biastype
        # at NONE; enable its existing position/velocity feedback explicitly.
        self.model.actuator_biastype[self.gripper_actuator_id] = mujoco.mjtBias.mjBIAS_AFFINE
        # The vendor pin anchors conflict with the equal-coordinate linkage.
        # Keep the five joint equalities as the one-DOF approximation, rather
        # than simultaneously imposing the incompatible connect constraints.
        for name in ('ag95_left_inner_link_closure', 'ag95_right_inner_link_closure'):
            index = self.model.equality(name).id
            self.model.eq_active0[index] = False
            self.data.eq_active[index] = False

    def reset(self, *args, **kwargs):
        result = super().reset(*args, **kwargs)
        # Shared planning reset deliberately sets near-frictionless pads for
        # its assisted grasp. This physical ROS variant must restore friction
        # after every reset. Keep torque, torsion and rolling settings unchanged.
        for gid in self._ag95_pad_geom_ids:
            self.model.geom_friction[gid, 0] = self.pad_sliding_friction
        mujoco.mj_forward(self.model, self.data)
        return result

    def _advance_ag95_command(self, ctrl: float) -> None:
        # Contact and the closed-linkage equalities, not qpos projection,
        # determine the resulting aperture. No virtual fruit attachment.
        self.data.ctrl[self.gripper_actuator_id] = np.clip(ctrl, 0., 255.)

    def stabilize_ag95_after_step(self) -> None:
        pass  # Do not undo contact solver corrections or teleport the banana.

    def _write_ag95_coordinate(self, coordinate: float) -> None:
        if not self._physical_step:
            super()._write_ag95_coordinate(coordinate)

    def step(self, action):
        self._physical_step = True
        try:
            return super().step(action)
        finally:
            self._physical_step = False

    def get_smolvla_state(self):
        state = super().get_smolvla_state().copy()
        # Use the measured normalized mechanism coordinate, not data.ctrl.
        # This is joint closedness, not a calibrated linear aperture in mm.
        state[6] = np.clip(self._current_ag95_coordinate() / .93, 0., 1.)
        return state
