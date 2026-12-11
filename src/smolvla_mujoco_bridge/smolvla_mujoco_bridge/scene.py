"""The bridge-local owner of one existing MuJoCo fruit scene."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from .contracts import validate_action


DEFAULT_GELLO_ROOT = Path(os.environ.get(
    "SMOLVLA_GELLO_ROOT", "/home/kaly-guo/CodeSpcae/gello_teleop"
))
DEFAULT_SCENE_PATH = DEFAULT_GELLO_ROOT / "scenes" / "scene_desktop_fruit_pick_place.xml"
DEFAULT_EXTERNAL_CAMERA_CALIBRATION = (
    DEFAULT_GELLO_ROOT
    / "calibration"
    / "external_20260729"
    / "calibration_result.json"
)


class FruitScene:
    """Own a fresh ``PickPlaceEnv`` without exposing MuJoCo model/data."""

    def __init__(
        self,
        *,
        scene_path: str | Path | None = None,
        domain_randomization: bool = False,
        seed: int | None = None,
        gello_root: str | Path | None = None,
        external_camera_calibration: str | Path | None = DEFAULT_EXTERNAL_CAMERA_CALIBRATION,
        viewer: bool = False,
        banana_model: str = 'capsule',
        pad_sliding_friction: float = .8,
        environment: object | None = None,
        renderer_factory: Callable[..., object] | None = None,
    ) -> None:
        self.seed = seed
        self._viewer_enabled = bool(viewer)
        self._renderer_factory = renderer_factory
        self._renderers: tuple[object, object] | None = None
        if environment is None:
            root = Path(gello_root) if gello_root is not None else DEFAULT_GELLO_ROOT
            root_text = str(root.resolve())
            if root_text not in sys.path:
                sys.path.insert(0, root_text)
            from .gripper_environment import FeedbackPickPlaceEnv

            environment_class = FeedbackPickPlaceEnv
            if banana_model == 'ycb_soft':
                from .softbody_environment import SoftBodyEnvironment
                environment_class = SoftBodyEnvironment
            environment = environment_class(
                scene_xml=str(scene_path or DEFAULT_SCENE_PATH),
                **({'banana_model': banana_model} if banana_model != 'ycb_soft' else {}),
                pad_sliding_friction=pad_sliding_friction,
                control_mode="smolvla_joint",
                domain_randomization=domain_randomization,
                steps_per_policy=5,
                render_mode="human" if viewer else None,
                external_camera_calibration=(
                    str(external_camera_calibration)
                    if external_camera_calibration is not None
                    else None
                ),
            )
            substeps = 0.01 / environment.model.opt.timestep
            if not np.isclose(substeps, round(substeps)) or substeps < 1:
                environment.close()
                raise ValueError("100 Hz bridge requires timestep dividing 0.01 s")
            environment.steps_per_policy = int(round(substeps))
            # Local ROS simulation profile; do not alter shared planning XML.
            if banana_model == 'ycb_soft':
                self.layout_metadata = environment.layout_metadata
            elif external_camera_calibration is not None:
                from .real_scene import apply_recorded_layout
                self.layout_metadata = apply_recorded_layout(environment)
            # MuJoCo 3.6 does not expose ``mujoco.viewer`` after a plain
            # ``import mujoco``.  PickPlaceEnv owns the actual passive viewer
            # call, so load the submodule only for this bridge-owned viewer.
            if self._viewer_enabled:
                import mujoco.viewer  # noqa: F401
        self._environment = environment

    def reset(self, *, seed: int | None = None) -> np.ndarray:
        result = self._environment.reset(seed=self.seed if seed is None else seed)
        # Gymnasium reset returns (observation, info); the SmolVLA state is the
        # independent robot/camera contract used by the policy client.
        del result
        return self.state()

    def state(self) -> np.ndarray:
        state = np.asarray(self._environment.get_smolvla_state(), dtype=np.float32)
        if state.shape != (7,) or not np.all(np.isfinite(state)):
            raise RuntimeError("PickPlaceEnv returned an invalid SmolVLA state")
        return state.copy()

    def step(self, action: object) -> None:
        self._environment.step(validate_action(action))

    def rgb_pair(self) -> tuple[np.ndarray, np.ndarray]:
        if hasattr(self._environment, "model") and hasattr(self._environment, "data"):
            return self._render_rgb_pair()
        wrist = self._validate_rgb(self._environment.render_camera("wrist"), "wrist")
        external = self._validate_rgb(
            self._environment.render_camera("external"), "external"
        )
        return wrist, external

    def close(self) -> None:
        if self._renderers is not None:
            for renderer in self._renderers:
                renderer.close()
            self._renderers = None
        self._environment.close()

    def render_viewer(self) -> bool:
        """Synchronize the bridge-owned passive viewer when it is enabled."""
        self._environment.render()
        viewer = getattr(self._environment, "viewer", None)
        return bool(viewer is None or viewer.is_running())

    def _render_rgb_pair(self) -> tuple[np.ndarray, np.ndarray]:
        if self._renderers is None:
            if self._renderer_factory is None:
                import mujoco
                self._renderer_factory = mujoco.Renderer
            model = self._environment.model
            self._renderers = (
                self._renderer_factory(model, 480, 640),
                self._renderer_factory(model, 480, 640),
            )
        wrist_renderer, external_renderer = self._renderers
        wrist_renderer.update_scene(self._environment.data, camera="d435i_rgb_camera")
        external_renderer.update_scene(
            self._environment.data, camera="external_rgb_camera"
        )
        wrist = self._validate_rgb(wrist_renderer.render(), "wrist")
        external = self._validate_rgb(external_renderer.render(), "external")
        return wrist, external

    @staticmethod
    def _validate_rgb(image: object, camera: str) -> np.ndarray:
        array = np.asarray(image)
        if array.shape != (480, 640, 3) or array.dtype != np.uint8:
            raise RuntimeError(f"{camera} camera must render uint8 RGB (480, 640, 3)")
        return array.copy()
