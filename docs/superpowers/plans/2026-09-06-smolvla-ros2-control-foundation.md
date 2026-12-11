# SmolVLA ROS 2 Control Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone ROS 2 Jazzy workspace where an interactive MuJoCo fruit-scene bridge and an existing-SmOlVLA policy client run in separate Conda environments.

**Architecture:** `smolvla_mujoco_bridge` owns a fresh `PickPlaceEnv`, passive MuJoCo viewer, physics, RGB rendering, and ROS observation/action topics. `smolvla_policy_client` imports—but does not alter—the existing SmolVLA runtime, inference worker, action scheduler, and controller; it adapts ROS messages to the existing observation/backend interfaces. The processes communicate only through latest-only ROS topics under a robot namespace.

**Tech Stack:** ROS 2 Jazzy, rclpy, sensor_msgs, trajectory_msgs, diagnostic_msgs, MuJoCo 3, NumPy, existing `gello_teleop` SmolVLA ONNX runtime.

**Spec:** `../specs/2026-09-06-smolvla-ros2-control-foundation-design.md`

## Global Constraints

- Create everything under `/home/kaly-guo/CodeSpcae/smolvla_ros2_ws`; do not edit `gello_teleop` or the existing `ros2_ws` while implementing this workspace.
- Bridge runs in `mujoco_ur5_py312`; policy client runs in `smolvla_ur5e`; both source `/opt/ros/jazzy/setup.bash`.
- Bridge scene defaults to `/home/kaly-guo/CodeSpcae/gello_teleop/scenes/scene_desktop_fruit_pick_place.xml`; never duplicate the scene, AG95 assets, or calibration files.
- Do not start RTDE, D435i/UVC, DH Modbus, MoveIt, or existing `ros2_ws` nodes.
- Preserve the existing ONNX worker, RTC logic, scheduler, and 300 ms controller inference deadline unchanged.
- Use `KEEP_LAST(1)` + `BEST_EFFORT` for state, image, and action topics; use `RELIABLE` for diagnostics.
- Bridge is the only process that may create or mutate its MuJoCo `model/data/viewer`.
- The new workspace has no Git repository; do not initialize one or create commits without explicit user direction.

---

## File Structure

```text
smolvla_ros2_ws/
├── README.md
├── src/
│   ├── smolvla_mujoco_bridge/
│   │   ├── package.xml
│   │   ├── setup.py
│   │   ├── resource/smolvla_mujoco_bridge
│   │   ├── launch/mujoco_bridge.launch.py
│   │   ├── config/bridge.yaml
│   │   ├── smolvla_mujoco_bridge/
│   │   │   ├── __init__.py
│   │   │   ├── contracts.py
│   │   │   ├── scene.py
│   │   │   └── bridge_node.py
│   │   └── test/test_contracts.py
│   └── smolvla_policy_client/
│       ├── package.xml
│       ├── setup.py
│       ├── resource/smolvla_policy_client
│       ├── launch/policy_client.launch.py
│       ├── config/policy_client.yaml
│       ├── smolvla_policy_client/
│       │   ├── __init__.py
│       │   ├── ros_observation.py
│       │   ├── ros_backend.py
│       │   └── policy_node.py
│       └── test/test_ros_adapters.py
└── docs/
```

### Task 1: Create the bridge package and its pure 7D contracts

**Files:**
- Create: `src/smolvla_mujoco_bridge/package.xml`
- Create: `src/smolvla_mujoco_bridge/setup.py`
- Create: `src/smolvla_mujoco_bridge/resource/smolvla_mujoco_bridge`
- Create: `src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/__init__.py`
- Create: `src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/contracts.py`
- Create: `src/smolvla_mujoco_bridge/test/test_contracts.py`

**Interfaces:**
- Produces: `ARM_JOINT_NAMES: tuple[str, ...]`, `validate_action(action) -> np.ndarray`, and `split_action(action) -> tuple[np.ndarray, float]`.
- Consumes: a finite 7-element action `[q0, q1, q2, q3, q4, q5, gripper_closedness]`.
- Guarantees: returned arm target is `float32 (6,)`; gripper is clipped to `[0.0, 1.0]`; invalid shape/non-finite input raises `ValueError`.

- [ ] **Step 1: Write the failing pure-contract tests**

```python
import numpy as np
import pytest
from smolvla_mujoco_bridge.contracts import split_action

def test_split_action_keeps_six_joint_targets_and_closedness():
    joints, closedness = split_action(np.arange(7, dtype=np.float32) / 6)
    assert joints.shape == (6,)
    assert closedness == 1.0

def test_split_action_rejects_nonfinite_or_wrong_shape():
    with pytest.raises(ValueError):
        split_action(np.zeros(6, dtype=np.float32))
    with pytest.raises(ValueError):
        split_action(np.array([0, 0, 0, 0, 0, 0, np.nan], np.float32))
```

- [ ] **Step 2: Run the tests to verify RED**

Run:

```bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
PYTHONPATH=src/smolvla_mujoco_bridge pytest -q src/smolvla_mujoco_bridge/test/test_contracts.py
```

Expected: FAIL because `smolvla_mujoco_bridge.contracts` does not exist.

- [ ] **Step 3: Create package metadata and implement the minimal contracts**

```python
ARM_JOINT_NAMES = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)

def split_action(action):
    values = np.asarray(action, dtype=np.float32)
    if values.shape != (7,) or not np.all(np.isfinite(values)):
        raise ValueError("action must be seven finite values")
    return values[:6].copy(), float(np.clip(values[6], 0.0, 1.0))
```

Set `package.xml` dependencies to `rclpy`, `std_msgs`, `sensor_msgs`, `trajectory_msgs`, and `diagnostic_msgs`; set `setup.py` entry point later in Task 3.

- [ ] **Step 4: Run the tests to verify GREEN**

Run the Step 2 command.

Expected: PASS.

### Task 2: Implement the MuJoCo scene owner and latest-action control primitive

**Files:**
- Create: `src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/scene.py`
- Modify: `src/smolvla_mujoco_bridge/test/test_contracts.py`

**Interfaces:**
- Consumes: `scene_path: Path`, `domain_randomization: bool`, `seed: int | None`.
- Produces: `FruitScene.reset() -> np.ndarray`, `FruitScene.state() -> np.ndarray`, `FruitScene.step(action: np.ndarray) -> None`, `FruitScene.rgb_pair() -> tuple[np.ndarray, np.ndarray]`, `FruitScene.close() -> None`.
- Guarantees: it owns one `PickPlaceEnv(control_mode="smolvla_joint", steps_per_policy=10)` and never shares `model` or `data` outside the bridge process.

- [ ] **Step 1: Write a failing fake-environment test**

```python
def test_scene_forwards_validated_action_to_existing_environment(fake_env):
    scene = FruitScene(environment=fake_env)
    scene.reset()
    scene.step(np.array([0, 1, 2, 3, 4, 5, 0.25], np.float32))
    np.testing.assert_allclose(fake_env.actions[-1], [0, 1, 2, 3, 4, 5, 0.25])
```

Provide a fake with `reset`, `get_smolvla_state`, `step`, `render_camera`, and `close`; do not import MuJoCo in this test.

- [ ] **Step 2: Run the test to verify RED**

Run:

```bash
PYTHONPATH=src/smolvla_mujoco_bridge pytest -q src/smolvla_mujoco_bridge/test/test_contracts.py
```

Expected: FAIL because `FruitScene` does not exist.

- [ ] **Step 3: Implement `FruitScene`**

```python
class FruitScene:
    def __init__(self, *, scene_path=None, domain_randomization=False,
                 seed=None, environment=None):
        if environment is None:
            from planning.pick_place_env import PickPlaceEnv
            environment = PickPlaceEnv(
                scene_xml=str(scene_path), control_mode="smolvla_joint",
                domain_randomization=domain_randomization, steps_per_policy=10,
            )
        self.environment, self.seed = environment, seed

    def step(self, action):
        self.environment.step(np.asarray(action, dtype=np.float32))
```

Implement `rgb_pair()` via `render_camera("wrist")` and `render_camera("external")`; assert each result is RGB `uint8 (480,640,3)`.

- [ ] **Step 4: Run the test to verify GREEN**

Run the Step 2 command.

Expected: PASS without GPU or ROS imports.

### Task 3: Implement the ROS 2 MuJoCo bridge with viewer ownership

**Files:**
- Create: `src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/bridge_node.py`
- Modify: `src/smolvla_mujoco_bridge/setup.py`
- Modify: `src/smolvla_mujoco_bridge/package.xml`
- Create: `src/smolvla_mujoco_bridge/launch/mujoco_bridge.launch.py`
- Create: `src/smolvla_mujoco_bridge/config/bridge.yaml`
- Test: `src/smolvla_mujoco_bridge/test/test_bridge_node.py`

**Interfaces:**
- Consumes: `/<ns>/command/joint_trajectory` and `/<ns>/command/gripper_closedness`.
- Produces: exactly the observation/status topics in the spec under `robot_namespace`.
- Produces CLI: `ros2 run smolvla_mujoco_bridge smolvla_mujoco_bridge`.
- Guarantees: command callbacks only replace a lock-protected latest target; only the bridge simulation loop invokes `FruitScene.step`.

- [ ] **Step 1: Write failing callback tests**

```python
def test_joint_trajectory_callback_replaces_only_the_latest_six_joint_target(node):
    node.receive_joint_target([0, 1, 2, 3, 4, 5])
    node.receive_joint_target([6, 7, 8, 9, 10, 11])
    np.testing.assert_allclose(node.latest_action()[:6], [6, 7, 8, 9, 10, 11])

def test_invalid_trajectory_does_not_replace_the_last_valid_target(node):
    node.receive_joint_target([0, 1, 2, 3, 4, 5])
    assert node.receive_joint_target([0, 1]) is False
    np.testing.assert_allclose(node.latest_action()[:6], [0, 1, 2, 3, 4, 5])
```

- [ ] **Step 2: Run the callback tests to verify RED**

Run:

```bash
source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312
source /opt/ros/jazzy/setup.bash
PYTHONPATH=src/smolvla_mujoco_bridge pytest -q src/smolvla_mujoco_bridge/test/test_bridge_node.py
```

Expected: FAIL because `MuJoCoFruitBridge` does not exist.

- [ ] **Step 3: Implement the node and launch assets**

Implement a `MuJoCoFruitBridge(Node)` with a 50 Hz bridge-owned simulation loop, 30 Hz image publication, 50 Hz state publication, and a 200 ms action watchdog. In `main()`, run the ROS executor in a helper thread and retain the MuJoCo passive viewer plus the simulation loop in the main thread; only that loop invokes `FruitScene.step`. Set state/image/action QoS to `QoSProfile(depth=1, reliability=BEST_EFFORT)`, status QoS to reliable depth 10. Translate the immediate trajectory point by `ARM_JOINT_NAMES`; reject missing/duplicated names or non-finite values. Publish `Image.encoding = "rgb8"`, `Image.step = 640 * 3`, and use `numpy.ndarray.tobytes()`.

Run the passive viewer in the bridge-owned simulation loop, not in the policy client. Add parameters `robot_namespace`, `scene_path`, `viewer`, `seed`, `domain_randomization`, `action_watchdog_ms` to `bridge.yaml` and the launch file.

- [ ] **Step 4: Run callback tests and a ROS graph smoke test**

Run callback tests from Step 2, then:

```bash
source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
colcon build --packages-select smolvla_mujoco_bridge
source install/setup.bash
ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py viewer:=true
```

In another sourced terminal run `ros2 topic list | rg '/smolvla_sim/'` and `ros2 topic echo /smolvla_sim/observation/joint_states --once`.

Expected: viewer opens; both camera topics, state, gripper, command, and status topics exist; state is 6D arm data.

### Task 4: Implement ROS observation cache and action backend for the existing policy controller

**Files:**
- Create: `src/smolvla_policy_client/package.xml`
- Create: `src/smolvla_policy_client/setup.py`
- Create: `src/smolvla_policy_client/resource/smolvla_policy_client`
- Create: `src/smolvla_policy_client/smolvla_policy_client/__init__.py`
- Create: `src/smolvla_policy_client/smolvla_policy_client/ros_observation.py`
- Create: `src/smolvla_policy_client/smolvla_policy_client/ros_backend.py`
- Create: `src/smolvla_policy_client/test/test_ros_adapters.py`

**Interfaces:**
- Produces: `RosObservationCache.snapshot(state, now_ns) -> Observation` and `RosActionBackend.step(joints, gripper_ctrl) -> BackendStepResult`.
- Consumes: latest decoded `rgb8` image for each camera, latest six-joint vector, and latest closedness value.
- Guarantees: cache requires two `uint8 (480,640,3)` images with local receive-time skew ≤50 ms and age ≤100 ms; backend publishes one immediate `JointTrajectory` and one clamped `Float32` per policy action.

- [ ] **Step 1: Write failing adapter tests without a ROS graph**

```python
def test_cache_rejects_unpaired_images():
    cache = RosObservationCache(monotonic_ns=lambda: 100)
    cache.update_wrist(np.zeros((480, 640, 3), np.uint8), received_ns=90)
    with pytest.raises(SensorNotReady):
        cache.snapshot(np.zeros(7, np.float32), 100)

def test_backend_publishes_six_joints_and_one_closedness(fake_publishers):
    backend = RosActionBackend(*fake_publishers)
    outcome = backend.step(np.arange(6), 127.5)
    assert outcome.ok is True
    assert fake_publishers.trajectory.positions == [0., 1., 2., 3., 4., 5.]
    assert fake_publishers.gripper.data == 0.5
```

- [ ] **Step 2: Run tests to verify RED**

Run:

```bash
source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e
source /opt/ros/jazzy/setup.bash
PYTHONPATH=src/smolvla_policy_client:/home/kaly-guo/CodeSpcae/gello_teleop \
  pytest -q src/smolvla_policy_client/test/test_ros_adapters.py
```

Expected: FAIL because the adapters do not exist.

- [ ] **Step 3: Implement the adapters**

`RosObservationCache` must copy incoming image arrays, timestamp them with `time.monotonic_ns()` on receipt, and construct existing `smolvla_edge_deploy.edge.autonomy_types.CameraFrame`/`Observation`. `RosActionBackend` must publish only valid finite values and return the existing `teleop.real.backends.BackendStepResult`; its `hold(q, None)` must publish no gripper command.

Use absolute `gello_teleop` path only from a ROS parameter named `gello_root`; prepend it to `sys.path` before importing existing modules. Do not copy runtime, worker, scheduler, or controller code.

- [ ] **Step 4: Run tests to verify GREEN**

Run the Step 2 command.

Expected: PASS.

### Task 5: Implement the policy ROS node and end-to-end launch workflow

**Files:**
- Create: `src/smolvla_policy_client/smolvla_policy_client/policy_node.py`
- Modify: `src/smolvla_policy_client/setup.py`
- Create: `src/smolvla_policy_client/launch/policy_client.launch.py`
- Create: `src/smolvla_policy_client/config/policy_client.yaml`
- Create: `README.md`
- Test: `src/smolvla_policy_client/test/test_policy_node.py`

**Interfaces:**
- Consumes: bridge topics from Task 3 and existing model directory config.
- Produces CLI: `ros2 run smolvla_policy_client smolvla_policy_client`.
- Guarantees: starts a ROS executor for subscriptions, then runs an existing `AutonomyController` with `RunMode.SIMULATION`, `RosObservationCache`, and `RosActionBackend`; it never imports `planning.pick_place_env`.

- [ ] **Step 1: Write a failing construction test**

```python
def test_policy_node_builds_existing_controller_with_ros_adapters(monkeypatch):
    created = {}
    monkeypatch.setattr(policy_node, "AutonomyController", lambda **kw: created.update(kw) or object())
    node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
    node.build_controller()
    assert isinstance(created["frames"], RosObservationCache)
    assert isinstance(created["backend"], RosActionBackend)
    assert created["mode"] is RunMode.SIMULATION
```

- [ ] **Step 2: Run test to verify RED**

Run:

```bash
source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e
source /opt/ros/jazzy/setup.bash
PYTHONPATH=src/smolvla_policy_client:/home/kaly-guo/CodeSpcae/gello_teleop \
  pytest -q src/smolvla_policy_client/test/test_policy_node.py
```

Expected: FAIL because `SmolVLAPolicyNode` does not exist.

- [ ] **Step 3: Implement policy-node lifecycle and launch assets**

Create subscriptions using latest-only QoS for the four observation topics. Keep a `MultiThreadedExecutor` spinning in a daemon thread while the controller runs in the main thread. Build the worker with the existing `start_inference_worker(models_dir, runtime_environment=...)`; on shutdown, signal controller stop, join executor thread, destroy node, and call `rclpy.shutdown()`.

Expose parameters `robot_namespace`, `models`, `gello_root`, `control_hz`, `inference_hz`, `execution_points`, `fixed_diffusion_noise_seed`, `log_dir`, and CUDA `LD_LIBRARY_PATH` setting. Provide a launch file and YAML whose model path matches the existing exported ONNX directory.

- [ ] **Step 4: Build and run the two-terminal integration test**

Terminal A:

```bash
source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
colcon build --packages-select smolvla_mujoco_bridge smolvla_policy_client
source install/setup.bash
ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py viewer:=true
```

Terminal B:

```bash
source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source install/setup.bash
export SMOLVLA_GPU_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$SMOLVLA_GPU_LIBS/cu13/lib:$SMOLVLA_GPU_LIBS/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ros2 launch smolvla_policy_client policy_client.launch.py
```

Expected: policy client reports existing ONNX self-test PASS and `model_mode=rtc`; bridge viewer shows arm/gripper action changes; no RTDE/camera serial logs appear; stopping Terminal B makes bridge report `action_watchdog_hold`.

### Task 6: Document operations, diagnostics, and future adapter boundary

**Files:**
- Modify: `README.md`
- Create: `docs/OPERATION.md`
- Create: `docs/ARCHITECTURE.md`

**Interfaces:**
- Consumes: final launch commands and topic contract from Tasks 3–5.
- Produces: standalone operator instructions that do not require reading `gello_teleop` implementation files.

- [ ] **Step 1: Write documentation acceptance checks**

Add a testable shell checklist to `README.md` requiring these exact checks:

```bash
ros2 topic hz /smolvla_sim/observation/joint_states
ros2 topic hz /smolvla_sim/camera/wrist/image_raw
ros2 topic echo /smolvla_sim/status --once
```

The documented expected rates are 50 Hz state and 30 Hz image.

- [ ] **Step 2: Verify initial documentation failure**

Run:

```bash
test -f README.md && rg -n 'action_watchdog_hold|/smolvla_sim/status' README.md
```

Expected: no README or no required diagnostic text before this task.

- [ ] **Step 3: Write operator and architecture documentation**

Document two explicit terminals/environments, CUDA exports, EGL/display requirements, topic list, viewer controls, `action_watchdog_hold`, stale image behavior, and clean shutdown order (client first, bridge second). In `ARCHITECTURE.md`, document that future `smolvla_hardware_bridge` consumes/publishes the same topics and that dual arms use namespaces rather than a changed policy protocol.

- [ ] **Step 4: Verify documentation and all package tests**

Run:

```bash
rg -n 'action_watchdog_hold|/smolvla_sim/status|mujoco_ur5_py312|smolvla_ur5e' README.md docs/*.md
source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312
source /opt/ros/jazzy/setup.bash
colcon test --packages-select smolvla_mujoco_bridge smolvla_policy_client
colcon test-result --verbose
```

Expected: documentation contains every required operation term; all tests pass.
