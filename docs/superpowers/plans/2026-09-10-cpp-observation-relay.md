# C++ Observation Relay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run ROS observation reception in a C++ process and present a safe latest-only shared-memory observation to the unchanged Python SmolVLA controller.

**Architecture:** `smolvla_observation_relay` owns C++ ROS subscriptions, decoding, source-stamp pairing and POSIX shared-memory writes. `smolvla_policy_client` uses a nonblocking mmap reader instead of ROS observation callbacks in `shared_memory` mode, but retains the existing worker, RTC, scheduler, `AutonomyController`, and ROS action publishers. A new simulation launch starts relay and policy together.

**Tech Stack:** ROS 2 Jazzy, C++17, `ament_cmake`, `rclcpp`, `sensor_msgs`, `cv_bridge`, OpenCV, POSIX `shm_open`/`mmap`/`flock`, Python 3.12 `mmap`/`fcntl`/NumPy, existing `rclpy` policy node.

**Spec:** `docs/superpowers/specs/2026-09-10-cpp-observation-relay-design.md`

## Global Constraints

- Do not alter `gello_teleop/smolvla_edge_deploy` worker, RTC, scheduler, controller, model artifacts, or the 300 ms inference deadline.
- Relay subscribes only; it never publishes actions, connects RTDE, or owns MuJoCo state/viewer.
- Shared memory is latest-only and protected with process-shared `flock`; reader lock contention never blocks controller.
- JPEG uses `RELIABLE + KEEP_LAST(1)` and raw fallback uses `BEST_EFFORT + KEEP_LAST(1)` on both bridge and relay.
- Source pairing is exact-first with a 50 ms bounded fallback; never combine a larger-skew pair.
- Policy node default retains direct ROS observation mode for compatibility; the new simulation launch explicitly selects `shared_memory`.
- The workspace has no Git repository; do not initialize a repository or create commits.

---

### Task 1: Create the C++ package and stable shared-memory ABI

**Files:**
- Create: `src/smolvla_observation_relay/CMakeLists.txt`
- Create: `src/smolvla_observation_relay/package.xml`
- Create: `src/smolvla_observation_relay/include/smolvla_observation_relay/observation_shm.hpp`
- Create: `src/smolvla_observation_relay/src/observation_shm.cpp`
- Create: `src/smolvla_observation_relay/test/test_observation_shm.cpp`

**Interfaces:**
- Produces `ObservationHeaderV1`, `SharedObservationWriter`, `sanitize_namespace_to_shm_name()` and `kObservationBytes`.
- Consumes two `640 * 480 * 3` RGB arrays plus source-derived monotonic timestamps and 7D state.
- Provides the ABI used by the Python reader in Task 3.

- [ ] **Step 1: Write failing C++ ABI tests**

```cpp
TEST(ObservationShm, mapsNamespaceToStableSafeName) {
  EXPECT_EQ(sanitize_namespace_to_shm_name("left_arm"),
            "/smolvla_observation_left_arm");
  EXPECT_EQ(sanitize_namespace_to_shm_name("/left/arm/"),
            "/smolvla_observation_left_arm");
}

TEST(ObservationShm, writerPublishesCoherentReadySnapshot) {
  SharedObservationWriter writer(unique_test_shm_name());
  writer.write(make_snapshot(/*generation=*/7));
  const auto header = read_header_under_shared_lock(writer.path());
  EXPECT_EQ(header.magic, kObservationMagic);
  EXPECT_EQ(header.abi_version, 1U);
  EXPECT_TRUE(header.flags & kReadyFlag);
  EXPECT_EQ(header.generation, 7U);
  EXPECT_EQ(header.state[6], 0.5F);
}
```

- [ ] **Step 2: Run the ABI test and verify it fails because the header/writer do not exist**

Run: `cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws && colcon test --packages-select smolvla_observation_relay --event-handlers console_direct+`

Expected: package/configuration failure or compiler error for missing `observation_shm.hpp`.

- [ ] **Step 3: Add ament/CMake package metadata**

Create an `ament_cmake` package requiring `rclcpp`, `sensor_msgs`, `std_msgs`, `cv_bridge`, `OpenCV`, and `ament_cmake_gtest`. Build a library named `smolvla_observation_shm` from `observation_shm.cpp`; export include directories and link `rt` only when the platform requires it. Register `test_observation_shm` with `ament_add_gtest` and link it to the library.

- [ ] **Step 4: Define ABI v1 and writer implementation**

Use a fixed C++ standard-layout header with explicit-width fields, `alignas(64)`, and static assertions. Its payload immediately follows the header in wrist/external order.

```cpp
constexpr std::uint32_t kObservationMagic = 0x534D4F42;  // "SMOB"
constexpr std::uint16_t kObservationAbiVersion = 1;
constexpr std::uint32_t kReadyFlag = 1U;
constexpr std::size_t kImageBytes = 640U * 480U * 3U;

struct alignas(64) ObservationHeaderV1 {
  std::uint32_t magic;
  std::uint16_t abi_version;
  std::uint16_t header_bytes;
  std::uint32_t total_bytes;
  std::uint32_t flags;
  std::uint64_t generation;
  std::int64_t wrist_captured_monotonic_ns;
  std::int64_t external_captured_monotonic_ns;
  std::int64_t wrist_received_monotonic_ns;
  std::int64_t external_received_monotonic_ns;
  std::int64_t joint_received_monotonic_ns;
  std::int64_t gripper_received_monotonic_ns;
  std::int32_t writer_pid;
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t channels;
  float state[7];
};
```

`SharedObservationWriter` creates/truncates the segment with `shm_open`, `ftruncate`, and `mmap`. In `write()`, acquire `flock(fd, LOCK_EX)`, copy header and both images, then unlock. In `clear_ready_and_unlink()`, acquire exclusive lock, clear `kReadyFlag`, `msync`, unmap, close and unlink. Reject bad image byte sizes and non-finite 7D state before writing.

- [ ] **Step 5: Run the C++ ABI tests and verify they pass**

Run: `cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws && colcon test --packages-select smolvla_observation_relay --event-handlers console_direct+ && colcon test-result --verbose`

Expected: namespace, layout, ready flag, payload ordering, and lock tests pass.

### Task 2: Implement C++ source-stamp pairing and relay node

**Files:**
- Create: `src/smolvla_observation_relay/include/smolvla_observation_relay/source_pairer.hpp`
- Create: `src/smolvla_observation_relay/src/source_pairer.cpp`
- Create: `src/smolvla_observation_relay/src/relay_node.cpp`
- Create: `src/smolvla_observation_relay/test/test_source_pairer.cpp`
- Modify: `src/smolvla_observation_relay/CMakeLists.txt`

**Interfaces:**
- `SourceStampedRgbPairer::update(Camera, ImageFrame)` returns `std::optional<RgbPair>`.
- `ImageFrame` carries RGB pixels, source ROS ns, source-derived monotonic capture ns and receive monotonic ns.
- `ObservationRelayNode` writes a valid latest snapshot through `SharedObservationWriter` and has no action publishers.

- [ ] **Step 1: Write failing pairer tests**

```cpp
TEST(SourcePairer, prefersExactSourceTimestamp) {
  SourceStampedRgbPairer pairer(3, 50ms);
  EXPECT_FALSE(pairer.update(Camera::kWrist, frame_at(100ns)));
  const auto pair = pairer.update(Camera::kExternal, frame_at(100ns));
  ASSERT_TRUE(pair);
  EXPECT_EQ(pair->wrist.source_ros_ns, pair->external.source_ros_ns);
}

TEST(SourcePairer, rejectsFramesBeyondConfiguredSourceSkew) {
  SourceStampedRgbPairer pairer(3, 50ms);
  pairer.update(Camera::kWrist, frame_at(100ns));
  EXPECT_FALSE(pairer.update(Camera::kExternal, frame_at(151ms)));
}
```

- [ ] **Step 2: Run and verify pairer test fails**

Run: `cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws && colcon test --packages-select smolvla_observation_relay --ctest-args -R source_pairer --event-handlers console_direct+`

Expected: compile failure for missing `SourceStampedRgbPairer`.

- [ ] **Step 3: Implement bounded pairer**

Keep a `std::map<int64_t, ImageFrame>` for each camera, trim to the three newest source timestamps, choose the greatest exact intersection first, otherwise choose the freshest candidate whose absolute source skew is at most the configured duration. Delete candidates through the consumed greatest source timestamp. Unit test one dropped 30 Hz frame at 33 ms to prove bounded fallback remains available.

- [ ] **Step 4: Implement relay subscriptions and snapshot writing**

Implement `ObservationRelayNode` with a `MultiThreadedExecutor` in `main`. Declare exactly the parameters in the spec. Build image topic suffixes as:

```cpp
const std::string image_suffix = image_transport == "jpeg"
    ? "camera/" + camera + "/image_compressed"
    : "camera/" + camera + "/image_raw";
```

Subscribe JPEG with `rclcpp::QoS(1).reliable()` and raw/state with `rclcpp::QoS(1).best_effort()`. Use `cv_bridge::toCvCopy(message, "rgb8")` for raw and compressed messages, reject any image not exactly 640×480 `CV_8UC3`, and copy RGB bytes into `ImageFrame`. Convert source ROS header time to local monotonic capture time using the same-host relation:

```cpp
capture_steady_ns = receive_steady_ns - std::max<int64_t>(
    0, receive_system_ns - source_ros_ns);
```

Maintain latest validated joint order using the existing six UR5e names, clamp finite gripper closedness to `[0,1]`, and write only when pair and state are both present. Header `READY` is cleared for invalid input. Add a one-second relay timing log with pair count, source skew, image input gap, write count, and lock-write max duration.

- [ ] **Step 5: Build and run all C++ relay tests**

Run: `cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws && colcon build --packages-select smolvla_observation_relay && colcon test --packages-select smolvla_observation_relay --event-handlers console_direct+ && colcon test-result --verbose`

Expected: ABI, lock, RGB conversion, exact/fallback pairing, skew rejection and state validation tests pass.

### Task 3: Add Python shared-memory observation reader

**Files:**
- Create: `src/smolvla_policy_client/smolvla_policy_client/shared_observation.py`
- Create: `src/smolvla_policy_client/test/test_shared_observation.py`
- Modify: `src/smolvla_policy_client/smolvla_policy_client/ros_observation.py`

**Interfaces:**
- `shared_memory_name(namespace: str) -> str` matches C++ namespace sanitization.
- `SharedMemoryObservationCache(shm_name, max_image_age_ns, max_image_skew_ns, ...)` implements `snapshot(state, now_ns)`, `latest_pair_ns()`, `current_state(now_ns)`, and `close()`.
- `SharedMemoryObservationCache` raises existing `SensorNotReady` for absent/not-ready/stale/unpaired data.

- [ ] **Step 1: Write failing Python reader tests using a temporary mmap file**

```python
def test_reader_copies_only_a_ready_complete_v1_snapshot(tmp_path):
    path = tmp_path / "smolvla_observation_test"
    write_v1_snapshot(path, generation=4, ready=True, captured_ns=900, now_ns=1_000)
    cache = SharedMemoryObservationCache.from_path(
        path, max_image_age_ns=200, max_image_skew_ns=50)
    observation = cache.snapshot(np.zeros(7, np.float32), now_ns=1_000)
    assert observation.cam1.rgb.shape == (480, 640, 3)
    assert cache.latest_pair_ns() > 0

def test_reader_rejects_stale_or_not_ready_segment(tmp_path):
    path = tmp_path / "smolvla_observation_test"
    write_v1_snapshot(path, generation=1, ready=False, captured_ns=1, now_ns=1)
    cache = SharedMemoryObservationCache.from_path(path, max_image_age_ns=100, max_image_skew_ns=50)
    with pytest.raises(SensorNotReady, match="shared-memory observation is not ready"):
        cache.snapshot(np.zeros(7, np.float32), now_ns=1)
```

- [ ] **Step 2: Run and verify reader tests fail**

Run: `source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e && source /opt/ros/jazzy/setup.bash && cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws/src/smolvla_policy_client && PYTHONPATH="$PWD:$PWD/test" python -m unittest -v test.test_shared_observation`

Expected: import error for `shared_observation`.

- [ ] **Step 3: Implement ABI-matching reader with nonblocking flock**

Mirror the C++ v1 header with a `ctypes.Structure` and assert header byte count before reading payload. Open `/dev/shm/<name-without-leading-slash>` with `os.open`, map `total_bytes`, then use `fcntl.flock(fd, LOCK_SH | LOCK_NB)`. If lock acquisition fails, leave the previous local cache untouched. If generation changed and `READY` is set, copy the header and both image ranges into private NumPy arrays while locked; release immediately afterwards. Never return mmap-backed arrays to the inference worker.

Use the existing `RosObservationCache` validation rules for image shape/age/skew and `SensorNotReady` messages. `current_state()` validates the header state flag, finite 7D state, 1 s state age and 100 ms joint/gripper skew. `close()` closes mmap and descriptor. An absent segment is retried by later refresh calls rather than treated as a fatal constructor error.

- [ ] **Step 4: Run reader and existing ROS adapter tests**

Run: `source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e && source /opt/ros/jazzy/setup.bash && cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws/src/smolvla_policy_client && PYTHONPATH="$PWD:$PWD/test" python -m unittest discover -v -s test -p 'test_*.py'`

Expected: shared-memory reader tests and all direct ROS adapter tests pass.

### Task 4: Select shared memory in the Python policy without changing controller logic

**Files:**
- Modify: `src/smolvla_policy_client/smolvla_policy_client/policy_node.py`
- Modify: `src/smolvla_policy_client/config/policy_client.yaml`
- Modify: `src/smolvla_policy_client/test/test_policy_node.py`

**Interfaces:**
- New parameters: `observation_source` (`ros` or `shared_memory`) and `shm_name` (empty means namespace-derived).
- In shared-memory mode `SmolVLAPolicyNode.frames` is `SharedMemoryObservationCache`; `current_state()` delegates to it.
- `build_controller()` remains unchanged except for receiving the compatible cache/state-reader objects.

- [ ] **Step 1: Write failing node-mode tests**

```python
def test_shared_memory_mode_does_not_create_ros_observation_subscriptions(monkeypatch):
    created_topics = []
    monkeypatch.setattr(SmolVLAPolicyNode, "create_subscription",
                        lambda self, *args: created_topics.append(args[1]))
    node = make_node(observation_source="shared_memory")
    assert created_topics == []
    assert isinstance(node.frames, SharedMemoryObservationCache)

def test_ros_mode_preserves_existing_camera_topic_contract():
    node = make_node(observation_source="ros", image_transport="jpeg")
    assert node._wrist_subscription.topic_name.endswith("image_compressed")
```

- [ ] **Step 2: Run and verify tests fail**

Run: `source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e && source /opt/ros/jazzy/setup.bash && cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws/src/smolvla_policy_client && PYTHONPATH="$PWD:$PWD/test" python -m unittest -v test.test_policy_node`

Expected: unknown parameter or unwanted subscription assertion failure.

- [ ] **Step 3: Implement source selection and no-executor main path**

Declare parameters with defaults `observation_source="ros"` and `shm_name=""`. When source is `shared_memory`, create the reader cache and do not instantiate joint/gripper/image subscriptions or the RGB pairer; create only action publishers/backend. `current_state()` calls `self.frames.current_state(time.monotonic_ns())`. In `main()`, call `node.run_controller()` directly for shared memory; only create and spin `SingleThreadedExecutor` for `ros` compatibility mode. Always call cache `close()` before `destroy_node()`.

Reject unknown source values at startup and preserve all existing model/provider parameter validation. Do not change `AutonomyController`, inference timing, action scheduler, or action backend behavior.

- [ ] **Step 4: Run policy test suite and rebuild package**

Run: `source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e && source /opt/ros/jazzy/setup.bash && cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws && colcon build --packages-select smolvla_policy_client && cd src/smolvla_policy_client && PYTHONPATH="$PWD:$PWD/test" python -m unittest discover -v -s test -p 'test_*.py'`

Expected: all policy tests pass; shared-memory mode has no observation callback/executor thread.

### Task 5: Add the simulation-policy launch and wire common parameters

**Files:**
- Create: `src/smolvla_policy_client/launch/simulation_policy.launch.py`
- Modify: `src/smolvla_policy_client/launch/policy_client.launch.py`
- Modify: `src/smolvla_policy_client/test/test_policy_node.py`

**Interfaces:**
- `simulation_policy.launch.py` starts `smolvla_observation_relay` then `smolvla_policy_client` with a shared namespace/transport/shm contract.
- `policy_client.launch.py` continues to run a single direct-ROS client with `observation_source:=ros` unless explicitly overridden.

- [ ] **Step 1: Write failing launch-configuration tests**

```python
def test_simulation_launch_passes_identical_namespace_transport_and_shm_to_both_nodes():
    launch = load_launch("simulation_policy.launch.py")
    parameters = node_parameter_maps(launch)
    assert parameters["smolvla_observation_relay"]["image_transport"] == "jpeg"
    assert parameters["smolvla_policy_client"]["observation_source"] == "shared_memory"
    assert parameters["smolvla_policy_client"]["shm_name"] == \
           parameters["smolvla_observation_relay"]["shm_name"]
```

- [ ] **Step 2: Run and verify launch test fails**

Run: `source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e && source /opt/ros/jazzy/setup.bash && cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws/src/smolvla_policy_client && PYTHONPATH="$PWD:$PWD/test" python -m unittest -v test.test_policy_node`

Expected: missing launch-file failure.

- [ ] **Step 3: Implement launch**

Declare `robot_namespace`, `models`, `gello_root`, `image_transport`, `shm_name`, `image_max_age_ms`, `image_max_skew_ms`, model/provider/TensorRT options, and runtime options once. Start the C++ relay as an ordinary `Node` with `image_max_skew_ms`, state limits and shared-memory name; start Python policy with active Conda Python prefix, `observation_source="shared_memory"`, the same namespace/transport/name, and all existing inference options. The reader's initial-state wait is the readiness barrier; do not use arbitrary sleep/TImerAction ordering.

- [ ] **Step 4: Build and inspect launch interfaces**

Run: `source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312 && source /opt/ros/jazzy/setup.bash && cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws && colcon build --packages-select smolvla_observation_relay smolvla_policy_client && source install/setup.bash && ros2 launch smolvla_policy_client simulation_policy.launch.py --show-args`

Expected: all model, relay, shared-memory and timing parameters appear once with documented defaults.

### Task 6: Update runbooks and verify the isolated system

**Files:**
- Modify: `README.md`
- Modify: `docs/ARCHITECTURE.md`
- Modify: `docs/OPERATION.md`
- Modify: `../gello_teleop/docs/SMOLVLA_SIMULATION_RUNBOOK.md`

**Interfaces:**
- README is the canonical two-terminal operational entry point.
- `SMOLVLA_SIMULATION_RUNBOOK.md` links users to this workspace for ROS 2 isolation.

- [ ] **Step 1: Update documentation before manual verification**

Document that Terminal A starts only the MuJoCo bridge/viewer. Replace every recommended Terminal B CUDA/TRT command with `simulation_policy.launch.py`; show the exact `SMOLVLA_GPU_LIBS`, `SMOLVLA_TRT_LIBS`, and `LD_LIBRARY_PATH` setup retained from the current README. Add diagnostics for `ros2 node list`, relay timing, `/dev/shm/smolvla_observation_smolvla_sim`, and audit stop reason. State that `policy_client.launch.py observation_source:=ros` is a direct-adapter diagnostic path, not the normal simulation entry point.

- [ ] **Step 2: Run all automated verification**

Run:

```bash
source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
colcon build --packages-select smolvla_observation_relay smolvla_mujoco_bridge smolvla_policy_client
colcon test --packages-select smolvla_observation_relay smolvla_mujoco_bridge --event-handlers console_direct+
source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e
cd src/smolvla_policy_client
PYTHONPATH="$PWD:$PWD/test" python -m unittest discover -v -s test -p 'test_*.py'
```

Expected: build exit code 0, C++ and bridge tests pass, Python policy tests pass.

- [ ] **Step 3: Run isolated TensorRT FP32 soak test**

Use a fresh `ROS_DOMAIN_ID=42` and two terminals:

```bash
# A: active mujoco_ur5_py312 environment
ROS_DOMAIN_ID=42 MUJOCO_GL=egl ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py \
  robot_namespace:=smolvla_probe viewer:=false image_transport:=jpeg timing_log_period_s:=1.0

# B: active smolvla_ur5e environment with documented TRT library paths
ROS_DOMAIN_ID=42 ros2 launch smolvla_policy_client simulation_policy.launch.py \
  robot_namespace:=smolvla_probe models:="$SMOLVLA_MODELS" \
  runtime_provider:=trt trt_fp16:=false \
  trt_engine_cache_dir:="$SMOLVLA_MODELS/engines/ort_trt_fp32" \
  max_runtime_s:=60.0
```

Verify: `self_test PASS`, relay reports about 30 Hz pairs, audit contains dispatch events, policy ends `runtime_timeout`, and no log contains `sensor_not_ready` or `inference_timeout`.

- [ ] **Step 4: Verify viewer path and cleanup**

Repeat the same launch with `viewer:=true max_runtime_s:=10.0`; confirm relay pair cadence and policy stop reason remain valid. Stop policy first, verify bridge reports `action_watchdog_hold`, then stop bridge. Confirm no relay, policy, inference worker, or probe shared-memory segment remains.

## Plan self-review

- Spec coverage: Tasks 1–2 implement the C++ ABI, QoS, pairing and safety boundary; Tasks 3–4 integrate the compatible Python reader without touching inference; Task 5 supplies the three-process launch; Task 6 updates both runbooks and executes the required automated and end-to-end verification.
- Placeholder scan: no `TBD`, `TODO`, unspecified interface, or implicit test requirement remains.
- Type consistency: C++ `ObservationHeaderV1`/`SharedObservationWriter` are the sole ABI source; Python `SharedMemoryObservationCache` consumes v1 and presents the existing cache interface to `SmolVLAPolicyNode`.
