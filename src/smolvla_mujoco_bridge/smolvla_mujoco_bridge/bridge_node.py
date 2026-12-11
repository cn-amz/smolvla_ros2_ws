"""ROS 2 owner node for the isolated MuJoCo SmolVLA fruit scene."""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import Float32
from trajectory_msgs.msg import JointTrajectory

from .contracts import ARM_JOINT_NAMES
from .scene import (
    DEFAULT_EXTERNAL_CAMERA_CALIBRATION,
    DEFAULT_GELLO_ROOT,
    DEFAULT_SCENE_PATH,
    FruitScene,
)


def camera_topic(camera: str, image_transport: str) -> str:
    """Return the camera topic suffix for the selected ROS image transport."""
    if camera not in {"wrist", "external"}:
        raise ValueError(f"unknown camera {camera!r}")
    if image_transport == "raw":
        return f"camera/{camera}/image_raw"
    if image_transport == "jpeg":
        return f"camera/{camera}/image_compressed"
    raise ValueError("image_transport must be 'raw' or 'jpeg'")


def encode_rgb_jpeg(image: np.ndarray, *, quality: int) -> bytes:
    """Encode one RGB frame for the compressed-image ROS transport."""
    array = np.asarray(image)
    if array.shape != (480, 640, 3) or array.dtype != np.uint8:
        raise ValueError("JPEG source must be uint8 RGB (480, 640, 3)")
    if not 1 <= int(quality) <= 100:
        raise ValueError("jpeg_quality must be in [1, 100]")
    ok, encoded = cv2.imencode(
        ".jpg",
        cv2.cvtColor(array, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
    )
    if not ok:
        raise RuntimeError("OpenCV failed to encode bridge RGB frame as JPEG")
    return encoded.tobytes()


def latest_qos() -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.BEST_EFFORT,
    )


def camera_qos(image_transport: str) -> QoSProfile:
    """Keep raw latest-only behavior, but reliably deliver compact JPEG pairs."""
    if image_transport not in {"raw", "jpeg"}:
        raise ValueError("image_transport must be 'raw' or 'jpeg'")
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=(
            ReliabilityPolicy.RELIABLE
            if image_transport == "jpeg"
            else ReliabilityPolicy.BEST_EFFORT
        ),
    )


class BridgeStageTiming:
    """Exact window totals plus bounded recent samples for timing quantiles."""

    def __init__(self, *, sample_capacity: int = 2048) -> None:
        if isinstance(sample_capacity, bool) or not isinstance(sample_capacity, int) or sample_capacity < 1:
            raise ValueError("sample_capacity must be a positive integer")
        self.sample_capacity = sample_capacity
        self._values: dict[str, list[int]] = {}
        self._samples: dict[str, deque[int]] = {}

    def add(self, stage: str, elapsed_ns: int) -> None:
        if elapsed_ns < 0:
            raise ValueError("elapsed_ns must not be negative")
        values = self._values.setdefault(stage, [0, 0, 0, 0])
        values[0] += 1
        values[1] += int(elapsed_ns)
        values[2] = max(values[2], int(elapsed_ns))
        if stage == "tick_work" and elapsed_ns > 10_000_000:
            values[3] += 1
        if stage not in self._samples:
            self._samples[stage] = deque(maxlen=self.sample_capacity)
        self._samples[stage].append(int(elapsed_ns))

    def snapshot_and_reset(self) -> dict[str, tuple[int, int, int]]:
        report = {
            stage: (values[0], values[1] // values[0], values[2])
            for stage, values in self._values.items()
        }
        self._values.clear()
        self._samples.clear()
        return report

    def snapshot_details_and_reset(self) -> dict[str, dict[str, int]]:
        """Quantiles use the latest samples, totals cover the full interval.

        When count exceeds sample_capacity the quantiles describe only the
        retained tail, not an unbiased estimate of the complete window.
        """
        report = {}
        for stage, values in self._values.items():
            samples = self._samples[stage]
            p50, p95, p99 = np.percentile(samples, [50, 95, 99])
            row = dict(count=values[0], mean_ns=values[1] // values[0],
                       max_ns=values[2], p50_ns=round(float(p50)),
                       p95_ns=round(float(p95)), p99_ns=round(float(p99)),
                       sample_count=len(samples), sample_capacity=self.sample_capacity)
            if stage == "tick_work":
                row["work_budget_overruns"] = values[3]
            report[stage] = row
        self._values.clear()
        self._samples.clear()
        return report


class MuJoCoFruitBridge(Node):
    """Receive latest-wins actions and publish a bridge-owned scene state."""

    def __init__(self, *, scene: FruitScene | object | None = None,
                 robot_namespace: str | None = None) -> None:
        super().__init__("smolvla_mujoco_bridge")
        self.declare_parameter("robot_namespace", "smolvla_sim")
        self.declare_parameter("scene_path", str(DEFAULT_SCENE_PATH))
        self.declare_parameter("gello_root", str(DEFAULT_GELLO_ROOT))
        self.declare_parameter(
            "external_camera_calibration", str(DEFAULT_EXTERNAL_CAMERA_CALIBRATION)
        )
        self.declare_parameter("viewer", True)
        self.declare_parameter("seed", -1)
        self.declare_parameter("domain_randomization", False)
        self.declare_parameter("action_watchdog_ms", 200)
        self.declare_parameter("timing_log_period_s", 0.0)
        self.declare_parameter("image_transport", "jpeg")
        self.declare_parameter("jpeg_quality", 95)
        self.declare_parameter("banana_model", "ycb_soft")
        self.declare_parameter("pad_sliding_friction", .8)

        self.robot_namespace = (robot_namespace or self.get_parameter(
            "robot_namespace").value).strip("/")
        if not self.robot_namespace:
            raise ValueError("robot_namespace must not be empty")
        self._viewer_enabled = bool(self.get_parameter("viewer").value)
        self._watchdog_ns = int(self.get_parameter("action_watchdog_ms").value) * 1_000_000
        if self._watchdog_ns <= 0:
            raise ValueError("action_watchdog_ms must be positive")
        timing_log_period_s = float(self.get_parameter("timing_log_period_s").value)
        if timing_log_period_s < 0:
            raise ValueError("timing_log_period_s must not be negative")
        self._timing_log_period_ns = round(timing_log_period_s * 1_000_000_000)
        self._image_transport = str(self.get_parameter("image_transport").value).lower()
        self._jpeg_quality = int(self.get_parameter("jpeg_quality").value)
        # Validate the transport once during startup, before publishers exist.
        camera_topic("wrist", self._image_transport)
        if not 1 <= self._jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in [1, 100]")

        if scene is None:
            seed_value = int(self.get_parameter("seed").value)
            scene = FruitScene(
                scene_path=Path(self.get_parameter("scene_path").value),
                gello_root=self.get_parameter("gello_root").value,
                seed=None if seed_value < 0 else seed_value,
                domain_randomization=bool(self.get_parameter("domain_randomization").value),
                external_camera_calibration=(
                    str(self.get_parameter("external_camera_calibration").value).strip()
                    or None
                ),
                viewer=self._viewer_enabled,
                banana_model=str(self.get_parameter("banana_model").value),
                pad_sliding_friction=float(self.get_parameter("pad_sliding_friction").value),
            )
        self._scene = scene
        if hasattr(scene, "_environment") and hasattr(scene._environment, "model"):
            import mujoco
            self.get_logger().info(
                f"scene={self.get_parameter('banana_model').value} "
                f"nflex={scene._environment.model.nflex} mujoco={mujoco.__version__} "
                f"python={sys.executable}")
        soft_config = getattr(getattr(scene, '_environment', None), '_replay_config', None)
        if soft_config is not None:
            self.get_logger().info(
                f"softbody contact profile: mount_filter={soft_config['pad_internal_contact_filter']} "
                f"compression_response={soft_config['pad_compression_barrier']} "
                f"adaptive_substeps={soft_config.get('adaptive_substeps', False)}")
        self._lock = threading.Lock()
        self._latest_action = np.asarray(self._scene.state(), dtype=np.float32).copy()
        self._last_command_ns = time.monotonic_ns()
        self._was_watchdog_holding = False
        self._stop_requested = False
        self._timing = BridgeStageTiming()
        self._next_timing_log_ns = 0
        self._timing_window_started_ns = 0
        self._last_image_published_ns = 0

        topic = lambda suffix: f"/{self.robot_namespace}/{suffix}"
        observation_qos = latest_qos()
        image_qos = camera_qos(self._image_transport)
        self._joint_publisher = self.create_publisher(
            JointState, topic("observation/joint_states"), observation_qos)
        self._gripper_publisher = self.create_publisher(
            Float32, topic("observation/gripper_closedness"), observation_qos)
        image_message_type = Image if self._image_transport == "raw" else CompressedImage
        self._wrist_publisher = self.create_publisher(
            image_message_type, topic(camera_topic("wrist", self._image_transport)), image_qos)
        self._external_publisher = self.create_publisher(
            image_message_type, topic(camera_topic("external", self._image_transport)), image_qos)
        self._status_publisher = self.create_publisher(
            DiagnosticArray, topic("status"), QoSProfile(depth=10))
        self._trajectory_subscription = self.create_subscription(
            JointTrajectory, topic("command/joint_trajectory"), self._on_trajectory, observation_qos)
        self._gripper_subscription = self.create_subscription(
            Float32, topic("command/gripper_closedness"), self._on_gripper, observation_qos)

    def receive_joint_target(self, positions: Sequence[float]) -> bool:
        values = np.asarray(positions, dtype=np.float32)
        if values.shape != (6,) or not np.all(np.isfinite(values)):
            return False
        with self._lock:
            self._latest_action[:6] = values
            self._last_command_ns = time.monotonic_ns()
        return True

    def receive_gripper_closedness(self, closedness: float) -> bool:
        if not np.isfinite(closedness):
            return False
        with self._lock:
            self._latest_action[6] = float(np.clip(closedness, 0.0, 1.0))
            self._last_command_ns = time.monotonic_ns()
        return True

    def latest_action(self) -> np.ndarray:
        with self._lock:
            return self._latest_action.copy()

    def _on_trajectory(self, message: JointTrajectory) -> None:
        if len(message.points) != 1 or set(message.joint_names) != set(ARM_JOINT_NAMES):
            self._publish_status("invalid_joint_trajectory", DiagnosticStatus.WARN)
            return
        point = message.points[0]
        if len(point.positions) != len(message.joint_names):
            self._publish_status("invalid_joint_trajectory", DiagnosticStatus.WARN)
            return
        mapped = dict(zip(message.joint_names, point.positions))
        if not self.receive_joint_target([mapped[name] for name in ARM_JOINT_NAMES]):
            self._publish_status("invalid_joint_trajectory", DiagnosticStatus.WARN)

    def _on_gripper(self, message: Float32) -> None:
        if not self.receive_gripper_closedness(float(message.data)):
            self._publish_status("invalid_gripper_closedness", DiagnosticStatus.WARN)

    def run(self) -> None:
        """Run physics/viewer on the caller's main thread until shutdown."""
        try:
            self._run_loop()
        finally:
            self._scene.close()

    def _run_loop(self) -> None:
        """Run the bridge loop; ``run`` owns unconditional scene cleanup."""
        self.initialize_scene()
        self._publish_status("ready", DiagnosticStatus.OK)
        sim_period_ns = 10_000_000  # 100 Hz; scene advances exactly 10 ms
        image_period_ns = 33_333_333  # 30 Hz
        next_tick_ns = time.monotonic_ns()
        next_image_ns = next_tick_ns
        self._next_timing_log_ns = next_tick_ns + self._timing_log_period_ns
        self._timing_window_started_ns = next_tick_ns
        while rclpy.ok() and not self._stop_requested:
            now_ns = time.monotonic_ns()
            if now_ns < next_tick_ns:
                time.sleep((next_tick_ns - now_ns) / 1_000_000_000)
                continue
            next_tick_ns += sim_period_ns
            with self._lock:
                action = self._latest_action.copy()
                watchdog_hold = now_ns - self._last_command_ns > self._watchdog_ns
            stage_started_ns = time.monotonic_ns()
            self._scene.step(action)
            self._record_timing("step", time.monotonic_ns() - stage_started_ns)
            stage_started_ns = time.monotonic_ns()
            self._publish_state(self._scene.state())
            self._record_timing("state_publish", time.monotonic_ns() - stage_started_ns)
            if watchdog_hold != self._was_watchdog_holding:
                self._publish_status(
                    "action_watchdog_hold" if watchdog_hold else "action_received",
                    DiagnosticStatus.WARN if watchdog_hold else DiagnosticStatus.OK,
                )
                self._was_watchdog_holding = watchdog_hold
            if now_ns >= next_image_ns:
                stage_started_ns = time.monotonic_ns()
                images = self._scene.rgb_pair()
                self._record_timing("rgb_pair", time.monotonic_ns() - stage_started_ns)
                stage_started_ns = time.monotonic_ns()
                self._publish_images(*images)
                image_published_ns = time.monotonic_ns()
                self._record_timing("image_publish", image_published_ns - stage_started_ns)
                if self._last_image_published_ns:
                    self._record_timing(
                        "image_gap", image_published_ns - self._last_image_published_ns)
                self._last_image_published_ns = image_published_ns
                # Skip missed image slots instead of rendering catch-up bursts.
                next_image_ns += max(1, (image_published_ns - next_image_ns)
                                     // image_period_ns + 1) * image_period_ns
            if self._viewer_enabled:
                stage_started_ns = time.monotonic_ns()
                viewer_running = self._scene.render_viewer()
                self._record_timing("viewer", time.monotonic_ns() - stage_started_ns)
                if not viewer_running:
                    self._publish_status("viewer_closed", DiagnosticStatus.WARN)
                    self._stop_requested = True
            self._record_timing("tick_work", time.monotonic_ns() - now_ns)
            self._maybe_log_timing(time.monotonic_ns())

    def initialize_scene(self) -> np.ndarray:
        """Reset and hold the real teleop home pose before any ROS action."""
        state = np.asarray(self._scene.reset(), dtype=np.float32)
        if state.shape != (7,) or not np.all(np.isfinite(state)):
            raise RuntimeError("scene reset did not return a finite 7D state")
        with self._lock:
            self._latest_action = state.copy()
            self._last_command_ns = time.monotonic_ns()
        return state.copy()

    def request_stop(self) -> None:
        self._stop_requested = True

    def _publish_state(self, state: np.ndarray) -> None:
        stamp = self.get_clock().now().to_msg()
        joint_state = JointState()
        joint_state.header.stamp = stamp
        joint_state.name = list(ARM_JOINT_NAMES)
        joint_state.position = state[:6].astype(float).tolist()
        self._joint_publisher.publish(joint_state)
        gripper = Float32()
        gripper.data = float(state[6])
        self._gripper_publisher.publish(gripper)

    def _publish_images(self, wrist: np.ndarray, external: np.ndarray) -> None:
        stamp = self.get_clock().now().to_msg()
        for publisher, image in ((self._wrist_publisher, wrist),
                                 (self._external_publisher, external)):
            if self._image_transport == "raw":
                message = Image()
                message.header.stamp = stamp
                message.height, message.width = image.shape[:2]
                message.encoding = "rgb8"
                message.is_bigendian = False
                message.step = int(message.width * 3)
                message.data = image.tobytes()
            else:
                message = CompressedImage()
                message.header.stamp = stamp
                message.format = "rgb8; jpeg compressed bgr8"
                message.data = encode_rgb_jpeg(image, quality=self._jpeg_quality)
            publisher.publish(message)

    def _record_timing(self, stage: str, elapsed_ns: int) -> None:
        if self._timing_log_period_ns:
            self._timing.add(stage, elapsed_ns)

    def _maybe_log_timing(self, now_ns: int) -> None:
        if not self._timing_log_period_ns or now_ns < self._next_timing_log_ns:
            return
        window_ns = now_ns - self._timing_window_started_ns
        if window_ns <= 0:
            return
        report = self._timing.snapshot_details_and_reset()
        parts = [
            f"{stage} count={row['count']} mean={row['mean_ns'] / 1_000_000:.1f}ms "
            f"max={row['max_ns'] / 1_000_000:.1f}ms "
            f"p50={row['p50_ns'] / 1_000_000:.1f}ms "
            f"p95={row['p95_ns'] / 1_000_000:.1f}ms "
            f"p99={row['p99_ns'] / 1_000_000:.1f}ms "
            f"samples={row['sample_count']}/{row['sample_capacity']} quantiles=recent"
            for stage, row in sorted(report.items())
        ]
        wall_s = window_ns / 1_000_000_000
        sim_s = report.get("step", {}).get("count", 0) * 0.01
        tick = report.get("tick_work", {})
        summary = (f"window_wall_s={wall_s:.3f} sim_s={sim_s:.3f} "
                   f"rtf={sim_s / wall_s:.3f} "
                   f"work_budget_overruns={tick.get('work_budget_overruns', 0)}/{tick.get('count', 0)}")
        self.get_logger().info("[bridge timing] " + " | ".join([summary, *parts]))
        self._timing_window_started_ns = now_ns
        self._next_timing_log_ns = now_ns + self._timing_log_period_ns

    def _publish_status(self, name: str, level: int) -> None:
        message = DiagnosticArray()
        message.header.stamp = self.get_clock().now().to_msg()
        status = DiagnosticStatus()
        status.level = level
        status.name = f"{self.robot_namespace}/bridge"
        status.message = name
        status.values = [KeyValue(key="action_watchdog_ms", value=str(self._watchdog_ns // 1_000_000))]
        message.status = [status]
        self._status_publisher.publish(message)


def create_bridge_executor() -> SingleThreadedExecutor:
    """Take commands on the spin thread before waiting for more ROS work.

    A pool handoff can leave unread subscription data waking its associated
    QoS waitables, spinning the Fast DDS wait set and starving physics of the
    GIL. Physics/viewer still run separately on the main thread.
    """
    return SingleThreadedExecutor()


def spin_bridge_executor(executor: SingleThreadedExecutor) -> None:
    """Treat context shutdown (including launch SIGINT) as normal termination."""
    try:
        executor.spin()
    except ExternalShutdownException:
        pass


def main() -> None:
    rclpy.init()
    node = MuJoCoFruitBridge()
    executor = create_bridge_executor()
    executor.add_node(node)
    thread = threading.Thread(target=spin_bridge_executor, args=(executor,),
                              name="smolvla-bridge-ros", daemon=True)
    thread.start()
    try:
        node.run()
    except KeyboardInterrupt:
        node.request_stop()
    finally:
        node.request_stop()
        executor.shutdown()
        thread.join()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
