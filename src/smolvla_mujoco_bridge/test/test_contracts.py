import inspect

import numpy as np
import pytest

from smolvla_mujoco_bridge.contracts import ARM_JOINT_NAMES, split_action, validate_action
from smolvla_mujoco_bridge.scene import DEFAULT_EXTERNAL_CAMERA_CALIBRATION, FruitScene


def test_split_action_keeps_six_joint_targets_and_clips_closedness():
    joints, closedness = split_action(np.arange(7, dtype=np.float32) / 6)

    assert joints.dtype == np.float32
    assert joints.shape == (6,)
    np.testing.assert_allclose(joints, np.arange(6, dtype=np.float32) / 6)
    assert closedness == 1.0


@pytest.mark.parametrize(
    "action",
    [np.zeros(6, dtype=np.float32), np.zeros((7, 1), dtype=np.float32),
     np.array([0, 0, 0, 0, 0, 0, np.nan], dtype=np.float32)],
)
def test_validate_action_rejects_wrong_shape_or_nonfinite_values(action):
    with pytest.raises(ValueError):
        validate_action(action)


def test_arm_joint_names_match_the_six_joint_trajectory_contract():
    assert len(ARM_JOINT_NAMES) == 6
    assert len(set(ARM_JOINT_NAMES)) == 6


def test_scene_defaults_to_the_validated_external_camera_calibration():
    calibration = inspect.signature(FruitScene).parameters[
        "external_camera_calibration"
    ].default
    assert calibration == DEFAULT_EXTERNAL_CAMERA_CALIBRATION


class FakeEnvironment:
    def __init__(self):
        self.actions = []
        self.closed = False

    def reset(self, *, seed=None):
        return "reset-observation", {"seed": seed}

    def get_smolvla_state(self):
        return np.arange(7, dtype=np.float32)

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32).copy())

    def render_camera(self, camera):
        assert camera in {"wrist", "external"}
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def close(self):
        self.closed = True

    def render(self):
        self.rendered = True


def test_scene_forwards_validated_action_to_existing_environment():
    environment = FakeEnvironment()
    scene = FruitScene(environment=environment)

    np.testing.assert_allclose(scene.reset(seed=17), np.arange(7, dtype=np.float32))
    scene.step(np.array([0, 1, 2, 3, 4, 5, 0.25], dtype=np.float32))

    np.testing.assert_allclose(environment.actions[-1], [0, 1, 2, 3, 4, 5, 0.25])


def test_scene_renders_two_rgb_cameras_and_closes_owned_environment():
    environment = FakeEnvironment()
    scene = FruitScene(environment=environment)

    wrist, external = scene.rgb_pair()
    assert wrist.shape == external.shape == (480, 640, 3)
    assert wrist.dtype == external.dtype == np.uint8
    scene.close()
    assert environment.closed is True


class RendererEnvironment(FakeEnvironment):
    model = object()
    data = object()


class FakeRenderer:
    def __init__(self, _model, height, width):
        self.height = height
        self.width = width
        self.cameras = []
        self.closed = False

    def update_scene(self, data, *, camera):
        assert data is RendererEnvironment.data
        self.cameras.append(camera)

    def render(self):
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


def test_scene_reuses_two_bridge_owned_renderers_for_rgb_pairs():
    environment = RendererEnvironment()
    created = []

    def make_renderer(*args):
        renderer = FakeRenderer(*args)
        created.append(renderer)
        return renderer

    scene = FruitScene(environment=environment, renderer_factory=make_renderer)
    scene.rgb_pair()
    scene.rgb_pair()

    assert len(created) == 2
    assert created[0].cameras == ["d435i_rgb_camera", "d435i_rgb_camera"]
    assert created[1].cameras == ["external_rgb_camera", "external_rgb_camera"]
    scene.close()
    assert all(renderer.closed for renderer in created)


def test_scene_owns_viewer_rendering_without_exposing_mujoco_data():
    environment = FakeEnvironment()
    scene = FruitScene(environment=environment)

    assert scene.render_viewer() is True
    assert environment.rendered is True
