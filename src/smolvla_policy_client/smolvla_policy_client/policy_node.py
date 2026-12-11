"""ROS 2 client that reuses the unmodified SmolVLA controller and worker."""

from __future__ import annotations

import threading
import time
import json
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import Float32
from trajectory_msgs.msg import JointTrajectory

from .gello_imports import DEFAULT_GELLO_ROOT, add_gello_root

add_gello_root()
from smolvla_edge_deploy.edge.controller import AutonomyController, RunMode  # noqa: E402
from smolvla_edge_deploy.edge.scheduler import ActionChunkScheduler  # noqa: E402
from smolvla_edge_deploy.edge.inference_worker import start_inference_worker  # noqa: E402

from .ros_backend import ARM_JOINT_NAMES, RosActionBackend
from .recovery import SessionWorker
from .ros_observation import (
    RgbFrame,
    RosObservationCache,
    SensorNotReady,
    SourceStampedRgbPairer,
    ros_stamp_to_monotonic_ns,
)
from .shared_observation import SharedMemoryObservationCache, shared_memory_name


def camera_topic(camera: str, image_transport: str) -> str:
    """Return the topic suffix matching the bridge image transport."""
    if camera not in {"wrist", "external"}:
        raise ValueError(f"unknown camera {camera!r}")
    if image_transport == "raw":
        return f"camera/{camera}/image_raw"
    if image_transport == "jpeg":
        return f"camera/{camera}/image_compressed"
    raise ValueError("image_transport must be 'raw' or 'jpeg'")


def latest_qos() -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.BEST_EFFORT,
    )


def camera_qos(image_transport: str) -> QoSProfile:
    """Match the bridge: compact JPEG pairs are reliable; raw is legacy best-effort."""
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


def create_policy_executor() -> SingleThreadedExecutor:
    """Serialize camera callbacks so a pair cannot be stranded by executor races."""
    return SingleThreadedExecutor()


def create_observation_cache(
    *,
    image_max_age_ms: int,
    image_max_skew_ms: int,
    on_not_ready,
) -> RosObservationCache:
    """Build the ROS-side image contract without changing the policy controller."""
    max_age_ms = int(image_max_age_ms)
    max_skew_ms = int(image_max_skew_ms)
    if max_age_ms <= 0:
        raise ValueError("image_max_age_ms must be positive")
    if max_skew_ms <= 0:
        raise ValueError("image_max_skew_ms must be positive")
    return RosObservationCache(
        max_age_ns=max_age_ms * 1_000_000,
        max_skew_ns=max_skew_ms * 1_000_000,
        on_not_ready=on_not_ready,
    )


class SmolVLAPolicyNode(Node):
    """Subscribe to bridge observations and dispatch existing policy actions."""

    def __init__(self, *, models_dir: Path | None = None,
                 parameter_overrides=None) -> None:
        super().__init__(
            "smolvla_policy_client", parameter_overrides=parameter_overrides)
        self.declare_parameter("robot_namespace", "smolvla_sim")
        self.declare_parameter("models", "")
        self.declare_parameter("gello_root", str(DEFAULT_GELLO_ROOT))
        self.declare_parameter("control_hz", 50.0)
        self.declare_parameter("inference_hz", 2.0)
        self.declare_parameter("execution_points", 25)
        self.declare_parameter("fixed_diffusion_noise_seed", 0)
        self.declare_parameter("runtime_provider", "cuda")
        self.declare_parameter("trt_fp16", False)
        self.declare_parameter("trt_engine_cache_dir", "")
        self.declare_parameter("log_dir", "autonomy_runs")
        self.declare_parameter("max_runtime_s", 60.0)
        # Deserializing the two ~1.6 GiB TensorRT plans can exceed one
        # minute even with a populated cache.  This bounds only pre-arm
        # worker initialization; the controller's inference safety budget is
        # unchanged.
        self.declare_parameter("worker_startup_timeout_s", 180.0)
        self.declare_parameter("state_max_age_ms", 1000)
        self.declare_parameter("state_max_skew_ms", 100)
        self.declare_parameter("image_transport", "jpeg")
        # The node-level safety default matches the physical-camera contract.
        # The simulation launch deliberately overrides only this bounded age.
        self.declare_parameter("image_max_age_ms", 100)
        self.declare_parameter("image_max_skew_ms", 50)
        self.declare_parameter("observation_source", "ros")
        self.declare_parameter("shm_name", "")

        add_gello_root(self.get_parameter("gello_root").value)
        self.robot_namespace = self.get_parameter("robot_namespace").value.strip("/")
        if not self.robot_namespace:
            raise ValueError("robot_namespace must not be empty")
        configured_models = str(self.get_parameter("models").value).strip()
        if models_dir is None and not configured_models:
            raise ValueError("models parameter is required")
        self.models_dir = models_dir if models_dir is not None else Path(configured_models)
        self._image_transport = str(self.get_parameter("image_transport").value).lower()
        camera_topic("wrist", self._image_transport)
        self._observation_source = str(
            self.get_parameter("observation_source").value).lower()
        if self._observation_source not in {"ros", "shared_memory"}:
            raise ValueError("observation_source must be 'ros' or 'shared_memory'")
        self._last_sensor_not_ready_reason: str | None = None
        if self._observation_source == "ros":
            self.frames = create_observation_cache(
                image_max_age_ms=self.get_parameter("image_max_age_ms").value,
                image_max_skew_ms=self.get_parameter("image_max_skew_ms").value,
                on_not_ready=self._on_sensor_not_ready,
            )
            self._rgb_pairer = SourceStampedRgbPairer(max_pending_per_camera=3)
            self._lock = threading.Lock()
            self._joint_state: np.ndarray | None = None
            self._gripper_closedness: float | None = None
            self._joint_updated_ns = 0
            self._gripper_updated_ns = 0
        else:
            configured_shm_name = str(self.get_parameter("shm_name").value).strip()
            self.frames = SharedMemoryObservationCache(
                configured_shm_name or shared_memory_name(self.robot_namespace),
                max_image_age_ns=int(self.get_parameter("image_max_age_ms").value) * 1_000_000,
                max_image_skew_ns=int(self.get_parameter("image_max_skew_ms").value) * 1_000_000,
                state_max_age_ns=int(self.get_parameter("state_max_age_ms").value) * 1_000_000,
                state_max_skew_ns=int(self.get_parameter("state_max_skew_ms").value) * 1_000_000,
                on_not_ready=self._on_sensor_not_ready,
            )
        self._stop_requested = False

        topic = lambda suffix: f"/{self.robot_namespace}/{suffix}"
        qos = latest_qos()
        image_qos = camera_qos(self._image_transport)
        self._trajectory_publisher = self.create_publisher(
            JointTrajectory, topic("command/joint_trajectory"), qos)
        self._gripper_publisher = self.create_publisher(
            Float32, topic("command/gripper_closedness"), qos)
        self.backend = RosActionBackend(self._trajectory_publisher, self._gripper_publisher)
        if self._observation_source == "ros":
            self._joint_subscription = self.create_subscription(
                JointState, topic("observation/joint_states"), self._on_joint_state, qos)
            self._gripper_subscription = self.create_subscription(
                Float32, topic("observation/gripper_closedness"), self._on_gripper, qos)
            if self._image_transport == "raw":
                self._wrist_subscription = self.create_subscription(
                    Image, topic(camera_topic("wrist", "raw")), self._on_wrist, image_qos)
                self._external_subscription = self.create_subscription(
                    Image, topic(camera_topic("external", "raw")), self._on_external, image_qos)
            else:
                self._wrist_subscription = self.create_subscription(
                    CompressedImage, topic(camera_topic("wrist", "jpeg")),
                    self._on_wrist_compressed, image_qos)
                self._external_subscription = self.create_subscription(
                    CompressedImage, topic(camera_topic("external", "jpeg")),
                    self._on_external_compressed, image_qos)

    def build_controller(self, *, worker=None):
        control_hz = float(self.get_parameter("control_hz").value)
        inference_hz = float(self.get_parameter("inference_hz").value)
        if control_hz <= 0 or inference_hz <= 0:
            raise ValueError("control_hz and inference_hz must be positive")
        execution_points = max(1, int(self.get_parameter("execution_points").value))
        derived_inference_hz = control_hz / execution_points
        if not np.isclose(inference_hz, derived_inference_hz, rtol=0.0, atol=1e-6):
            raise ValueError(
                "inference_hz and execution_points disagree for control_hz"
            )
        controller = AutonomyController(
            backend=self.backend,
            frames=self.frames,
            worker=worker,
            state_reader=self.current_state,
            mode=RunMode.SIMULATION,
            audit_root=Path(self.get_parameter("log_dir").value),
            control_dt_ns=round(1_000_000_000 / control_hz),
            max_runtime_ns=round(float(self.get_parameter("max_runtime_s").value) * 1_000_000_000),
            inference_period_points=execution_points,
            stop_requested=lambda: self._stop_requested or not rclpy.ok(),
        )
        # Model points keep their exported temporal spacing independently of
        # the servo sampling rate. Never play a 50 Hz chunk twice as fast.
        config_path = self.models_dir / "deploy_config.json"
        model_hz = 50.0
        if config_path.is_file():
            model_hz = float(json.loads(config_path.read_text())["fps"])
        if not np.isfinite(model_hz) or model_hz <= 0:
            raise ValueError("model fps must be finite and positive")
        controller.scheduler = ActionChunkScheduler(
            control_dt_ns=round(1_000_000_000 / model_hz))
        return controller

    def run_controller(self) -> str:
        self.get_logger().info("startup: waiting for initial robot state (up to 5 s)")
        self._wait_for_initial_state()
        seed = int(self.get_parameter("fixed_diffusion_noise_seed").value)
        runtime_provider = str(self.get_parameter("runtime_provider").value).lower()
        if runtime_provider == "tensorrt":
            runtime_provider = "trt"
        if runtime_provider not in {"cuda", "trt"}:
            raise ValueError("runtime_provider must be 'cuda' or 'trt'")
        cache_value = str(self.get_parameter("trt_engine_cache_dir").value).strip()
        worker_startup_timeout_s = float(
            self.get_parameter("worker_startup_timeout_s").value)
        if not np.isfinite(worker_startup_timeout_s) or worker_startup_timeout_s <= 0:
            raise ValueError("worker_startup_timeout_s must be a positive finite value")
        startup_started = time.monotonic()
        self.get_logger().info(
            f"startup: loading {runtime_provider} worker and running model self-test; "
            f"timeout={worker_startup_timeout_s:.0f}s models={self.models_dir} "
            f"cache={cache_value or 'default'}")
        worker = start_inference_worker(
            self.models_dir,
            fixed_diffusion_noise_seed=None if seed < 0 else seed,
            runtime_provider=runtime_provider,
            trt_engine_cache_dir=None if not cache_value else Path(cache_value),
            trt_fp16=bool(self.get_parameter("trt_fp16").value),
        )
        try:
            self._wait_for_worker_ready(worker, timeout_s=worker_startup_timeout_s)
            self.get_logger().info(
                f"startup: worker ready after {time.monotonic()-startup_started:.1f}s; waiting for fresh RGB")
            self._wait_for_observation_after(time.monotonic_ns())
            self.get_logger().info("startup: fresh observation ready; starting policy control")
            session_deadline = time.monotonic_ns() + round(
                float(self.get_parameter("max_runtime_s").value) * 1_000_000_000)
            # A new worker has no pre-session results. On recovery the fence
            # must precede the fresh-frame wait, not follow it.
            fence_ns = 0
            while True:
                controller = self.build_controller(worker=SessionWorker(worker, fence_ns, self.get_logger()))
                controller.max_runtime_ns = session_deadline - time.monotonic_ns()
                if controller.max_runtime_ns <= 0:
                    return "runtime_timeout"
                reason = controller.run()
                if reason != "sensor_not_ready" or self._observation_source != "shared_memory":
                    return reason
                state = np.asarray(self.current_state(), dtype=np.float32)
                if state.shape != (7,) or not np.all(np.isfinite(state)):
                    return "invalid_state"
                self.backend.hold(state[:6], float(state[6]) * 255.0)
                self.get_logger().warn("sensor pause: holding current state; waiting up to 2 s for fresh RGB")
                try:
                    fence_ns = time.monotonic_ns()
                    self._wait_for_observation_after(fence_ns, timeout_s=2.0)
                except RuntimeError:
                    return "sensor_recovery_timeout"
                if self._stop_requested or not rclpy.ok():
                    return "operator_stop"
                self.get_logger().info("sensor resumed: fresh action queue; pre-pause results discarded")
        finally:
            worker.close()

    @staticmethod
    def _wait_for_worker_ready(worker, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while not worker.raise_if_failed(timeout_s=0.05):
            if time.monotonic() >= deadline:
                raise RuntimeError("inference worker startup timed out")

    def _wait_for_observation_after(self, after_ns: int, timeout_s: float = 2.0) -> None:
        """Start the original controller from a post-warmup RGB pair."""
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and not self._stop_requested:
            now_ns = time.monotonic_ns()
            if self.frames.latest_pair_ns() > after_ns:
                try:
                    self.frames.snapshot(self.current_state(), now_ns)
                except SensorNotReady:
                    pass
                else:
                    return
            if time.monotonic() >= deadline:
                raise RuntimeError("no fresh RGB pair after inference worker warmup")
            time.sleep(0.002)

    def _wait_for_initial_state(self, timeout_s: float = 5.0) -> None:
        """Avoid racing the first controller tick against ROS subscriptions."""
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and not self._stop_requested:
            if np.all(np.isfinite(self.current_state())):
                return
            if time.monotonic() >= deadline:
                if self._observation_source == "shared_memory":
                    raise RuntimeError("no fresh relay state after 5 s")
                with self._lock:
                    missing = []
                    if self._joint_state is None:
                        missing.append("joint_states")
                    if self._gripper_closedness is None:
                        missing.append("gripper_closedness")
                raise RuntimeError(
                    "no fresh bridge state after 5 s; missing "
                    + (", ".join(missing) if missing else "fresh messages")
                )
            time.sleep(0.02)

    def current_state(self) -> np.ndarray:
        if self._observation_source == "shared_memory":
            return self.frames.current_state(time.monotonic_ns())
        with self._lock:
            joints = None if self._joint_state is None else self._joint_state.copy()
            gripper = self._gripper_closedness
            joint_ns = self._joint_updated_ns
            gripper_ns = self._gripper_updated_ns
        now_ns = time.monotonic_ns()
        max_age_ns = int(self.get_parameter("state_max_age_ms").value) * 1_000_000
        max_skew_ns = int(self.get_parameter("state_max_skew_ms").value) * 1_000_000
        if (joints is None or gripper is None or
                now_ns - min(joint_ns, gripper_ns) > max_age_ns or
                abs(joint_ns - gripper_ns) > max_skew_ns):
            return np.full(7, np.nan, dtype=np.float32)
        return np.concatenate((joints, np.asarray([gripper], dtype=np.float32)))

    def request_stop(self) -> None:
        self._stop_requested = True

    def _on_joint_state(self, message: JointState) -> None:
        if len(message.name) != 6 or len(message.position) != 6:
            return
        if set(message.name) != set(ARM_JOINT_NAMES):
            return
        values = np.asarray([dict(zip(message.name, message.position))[name]
                             for name in ARM_JOINT_NAMES], dtype=np.float32)
        if not np.all(np.isfinite(values)):
            return
        with self._lock:
            self._joint_state = values
            self._joint_updated_ns = time.monotonic_ns()

    def _on_gripper(self, message: Float32) -> None:
        value = float(message.data)
        if not np.isfinite(value):
            return
        with self._lock:
            self._gripper_closedness = float(np.clip(value, 0.0, 1.0))
            self._gripper_updated_ns = time.monotonic_ns()

    def _on_wrist(self, message: Image) -> None:
        self._on_rgb(message, "wrist")

    def _on_external(self, message: Image) -> None:
        self._on_rgb(message, "external")

    def _on_wrist_compressed(self, message: CompressedImage) -> None:
        self._on_compressed_rgb(message, "wrist")

    def _on_external_compressed(self, message: CompressedImage) -> None:
        self._on_compressed_rgb(message, "external")

    def _on_rgb(self, message: Image, camera: str) -> None:
        received_monotonic_ns = time.monotonic_ns()
        received_ros_ns = self.get_clock().now().nanoseconds
        image = self._decode_rgb(message)
        self._cache_rgb(
            image,
            message,
            camera,
            received_monotonic_ns=received_monotonic_ns,
            received_ros_ns=received_ros_ns,
        )

    def _on_compressed_rgb(self, message: CompressedImage, camera: str) -> None:
        received_monotonic_ns = time.monotonic_ns()
        received_ros_ns = self.get_clock().now().nanoseconds
        self._cache_rgb(
            self._decode_compressed_rgb(message),
            message,
            camera,
            received_monotonic_ns=received_monotonic_ns,
            received_ros_ns=received_ros_ns,
        )

    def _cache_rgb(
        self,
        image: np.ndarray | None,
        message,
        camera: str,
        *,
        received_monotonic_ns: int,
        received_ros_ns: int,
    ) -> None:
        if image is None:
            return
        source_ros_ns = (
            int(message.header.stamp.sec) * 1_000_000_000
            + int(message.header.stamp.nanosec)
        )
        captured_ns = ros_stamp_to_monotonic_ns(
            source_ros_ns=source_ros_ns,
            received_ros_ns=received_ros_ns,
            received_monotonic_ns=received_monotonic_ns,
        )
        pair = self._rgb_pairer.update(
            camera,
            source_ns=source_ros_ns,
            frame=RgbFrame(
                image=image,
                captured_ns=captured_ns,
                received_ns=time.monotonic_ns(),
            ),
        )
        if pair is not None:
            self.frames.update_pair(*pair)

    def _on_sensor_not_ready(self, reason: str) -> None:
        if reason != self._last_sensor_not_ready_reason:
            self._last_sensor_not_ready_reason = reason
            self.get_logger().warning(f"observation rejected: {reason}")

    @staticmethod
    def _decode_rgb(message: Image) -> np.ndarray | None:
        if message.encoding != "rgb8" or message.height != 480 or message.width != 640:
            return None
        data = np.frombuffer(bytes(message.data), dtype=np.uint8)
        if data.size != 480 * 640 * 3:
            return None
        return data.reshape(480, 640, 3)

    @staticmethod
    def _decode_compressed_rgb(message: CompressedImage) -> np.ndarray | None:
        if "jpeg" not in message.format.lower():
            return None
        encoded = np.frombuffer(bytes(message.data), dtype=np.uint8)
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (480, 640, 3):
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    rclpy.init()
    node = SmolVLAPolicyNode()
    executor = None
    if node._observation_source == "ros":
        executor = create_policy_executor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, name="smolvla-policy-ros", daemon=True)
        thread.start()
    try:
        reason = node.run_controller()
        node.get_logger().info(f"controller stopped: {reason}")
    except KeyboardInterrupt:
        node.request_stop()
    finally:
        node.request_stop()
        if executor is not None:
            executor.shutdown()
        close_frames = getattr(node.frames, "close", None)
        if close_frames is not None:
            close_frames()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
