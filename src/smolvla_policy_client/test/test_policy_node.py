import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import ReliabilityPolicy
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import CompressedImage

from smolvla_policy_client import policy_node
from smolvla_policy_client.ros_backend import RosActionBackend
from smolvla_policy_client.ros_observation import RosObservationCache
from smolvla_policy_client.shared_observation import SharedMemoryObservationCache


class SmolVLAPolicyNodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def test_build_controller_uses_existing_controller_with_ros_adapters(self):
        created = {}

        def fake_controller(**kwargs):
            created.update(kwargs)
            return SimpleNamespace()

        node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
        try:
            node.set_parameters([
                Parameter("execution_points", value=5),
                Parameter("inference_hz", value=10.0),
            ])
            with patch.object(policy_node, "AutonomyController", fake_controller):
                node.build_controller(worker=object())
            self.assertIsInstance(created["frames"], RosObservationCache)
            self.assertIsInstance(created["backend"], RosActionBackend)
            self.assertIs(created["mode"], policy_node.RunMode.SIMULATION)
            self.assertEqual(created["inference_period_points"], 5)
        finally:
            node.destroy_node()

    def test_100hz_servo_preserves_model_timebase_and_delayed_interpolation(self):
        from smolvla_edge_deploy.edge.autonomy_types import InferenceResult

        node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
        try:
            node.set_parameters([
                Parameter("control_hz", value=100.0),
                Parameter("execution_points", value=50),
                Parameter("inference_hz", value=2.0),
            ])
            controller = node.build_controller(worker=object())
            self.assertEqual(controller.control_dt_ns, 10_000_000)
            self.assertEqual(controller.scheduler.control_dt_ns, 20_000_000)
            self.assertEqual(controller.inference_period_points, 50)
            chunk = np.repeat(np.arange(50, dtype=np.float32)[:, None] / 100, 7, axis=1)
            scheduler = controller.scheduler
            scheduler.seed(np.zeros(6), 0)
            publication = scheduler.publish(InferenceResult(
                chunk=chunk, observed_ns=0, started_ns=0,
                finished_ns=150_000_000, rtc_used=True,
            ), 150_000_000)
            self.assertEqual(publication.first_action_position, 7.5)
            for at_ns, expected in [(150_000_000, .075), (160_000_000, .08), (900_000_000, .45)]:
                np.testing.assert_allclose(scheduler.next_action_at(at_ns).action[:6], expected)
        finally:
            node.destroy_node()

    def test_shared_memory_mode_has_no_ros_observation_subscriptions(self):
        node = policy_node.SmolVLAPolicyNode(
            models_dir=Path("models"),
            parameter_overrides=[
                Parameter("observation_source", value="shared_memory"),
                Parameter("shm_name", value="/smolvla_observation_policy_test"),
            ],
        )
        try:
            self.assertIsInstance(node.frames, SharedMemoryObservationCache)
            self.assertFalse(hasattr(node, "_joint_subscription"))
            self.assertFalse(hasattr(node, "_wrist_subscription"))
        finally:
            node.frames.close()
            node.destroy_node()

    def test_ros_mode_keeps_the_existing_camera_subscription_contract(self):
        node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
        try:
            self.assertIsInstance(node.frames, RosObservationCache)
            self.assertTrue(node._wrist_subscription.topic_name.endswith("image_compressed"))
        finally:
            node.destroy_node()

    def test_node_requires_an_explicit_models_parameter(self):
        """A launch omission must not silently resolve to the workspace root."""
        with self.assertRaisesRegex(ValueError, "models parameter is required"):
            policy_node.SmolVLAPolicyNode()

    def test_build_controller_rejects_disagreeing_timing_parameters(self):
        node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
        try:
            node.set_parameters([
                Parameter("execution_points", value=5),
                Parameter("inference_hz", value=2.0),
            ])
            with self.assertRaises(ValueError):
                node.build_controller(worker=object())
        finally:
            node.destroy_node()

    def test_run_controller_forwards_trt_options_to_existing_worker(self):
        class Worker:
            def close(self):
                return None

        worker = Worker()
        node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
        try:
            node.set_parameters([
                Parameter("runtime_provider", value="trt"),
                Parameter("trt_fp16", value=True),
                Parameter(
                    "trt_engine_cache_dir",
                    value="models/engines/ort_trt_fp16",
                ),
            ])
            with (
                patch.object(node, "_wait_for_initial_state"),
                patch.object(node, "_wait_for_worker_ready") as wait_for_worker_ready,
                patch.object(node, "_wait_for_observation_after"),
                patch.object(node, "build_controller") as build_controller,
                patch.object(policy_node, "start_inference_worker", return_value=worker) as start_worker,
            ):
                build_controller.return_value.run.return_value = "operator_stop"
                self.assertEqual(node.run_controller(), "operator_stop")
            start_worker.assert_called_once_with(
                Path("models"),
                fixed_diffusion_noise_seed=0,
                runtime_provider="trt",
                trt_engine_cache_dir=Path("models/engines/ort_trt_fp16"),
                trt_fp16=True,
            )
            wait_for_worker_ready.assert_called_once_with(worker, timeout_s=180.0)
        finally:
            node.destroy_node()

    def test_sensor_pause_holds_then_rebuilds_controller_and_closes_worker_once(self):
        from unittest.mock import Mock
        worker = Mock()
        node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
        node._observation_source = "shared_memory"
        first, second = Mock(), Mock()
        first.run.return_value = "sensor_not_ready"
        second.run.return_value = "runtime_timeout"
        try:
            with (
                patch.object(node, "_wait_for_initial_state"),
                patch.object(node, "_wait_for_worker_ready"),
                patch.object(node, "_wait_for_observation_after") as wait,
                patch.object(node, "current_state", return_value=np.array([1, 2, 3, 4, 5, 6, .5])),
                patch.object(node.backend, "hold") as hold,
                patch.object(node, "build_controller", side_effect=[first, second]) as build,
                patch.object(policy_node, "start_inference_worker", return_value=worker),
            ):
                self.assertEqual(node.run_controller(), "runtime_timeout")
                self.assertEqual(build.call_count, 2)
                self.assertEqual(wait.call_count, 2)
                self.assertEqual(build.call_args_list[0].kwargs["worker"].after_ns, 0)
                self.assertEqual(
                    build.call_args_list[1].kwargs["worker"].after_ns,
                    wait.call_args_list[1].args[0],
                )
                np.testing.assert_array_equal(hold.call_args.args[0], [1, 2, 3, 4, 5, 6])
                self.assertEqual(hold.call_args.args[1], 127.5)
                self.assertLessEqual(second.max_runtime_ns, first.max_runtime_ns)
                worker.close.assert_called_once()
        finally:
            node.destroy_node()

    def test_current_state_tolerates_render_jitter_but_rejects_old_or_skewed_parts(self):
        node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
        try:
            node._joint_state = np.zeros(6, dtype=np.float32)
            node._gripper_closedness = 0.25
            node._joint_updated_ns = 0
            node._gripper_updated_ns = 10_000_000
            with patch.object(policy_node.time, "monotonic_ns", return_value=500_000_000):
                self.assertTrue(np.all(np.isfinite(node.current_state())))
            with patch.object(policy_node.time, "monotonic_ns", return_value=1_100_000_000):
                self.assertFalse(np.all(np.isfinite(node.current_state())))
            node._gripper_updated_ns = 200_000_000
            with patch.object(policy_node.time, "monotonic_ns", return_value=300_000_000):
                self.assertFalse(np.all(np.isfinite(node.current_state())))
        finally:
            node.destroy_node()

    def test_compressed_callback_decoder_restores_rgb_model_frame(self):
        """Catches BGR output or acceptance of a malformed compressed payload."""
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[:, :320] = (0, 0, 255)
        rgb[:, 320:] = (255, 255, 0)
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        self.assertTrue(ok)
        message = CompressedImage()
        message.format = "rgb8; jpeg compressed bgr8"
        message.data = encoded.tobytes()

        decoded = policy_node.SmolVLAPolicyNode._decode_compressed_rgb(message)

        self.assertEqual(decoded.shape, (480, 640, 3))
        self.assertEqual(decoded.dtype, np.uint8)
        self.assertLess(
            np.abs(decoded.astype(np.int16) - rgb.astype(np.int16)).mean(),
            3.0,
        )
        message.data = b"not-a-jpeg"
        self.assertIsNone(policy_node.SmolVLAPolicyNode._decode_compressed_rgb(message))

    def test_jpeg_camera_qos_matches_bridge_reliable_delivery_contract(self):
        self.assertEqual(
            policy_node.camera_qos("jpeg").reliability,
            ReliabilityPolicy.RELIABLE,
        )
        self.assertEqual(
            policy_node.camera_qos("raw").reliability,
            ReliabilityPolicy.BEST_EFFORT,
        )

    def test_policy_executor_serializes_ros_callbacks_for_camera_pair_ordering(self):
        executor = policy_node.create_policy_executor()
        try:
            self.assertIsInstance(executor, SingleThreadedExecutor)
        finally:
            executor.shutdown()

    def test_simulation_observation_cache_allows_a_configured_bounded_age(self):
        cache = policy_node.create_observation_cache(
            image_max_age_ms=250,
            image_max_skew_ms=50,
            on_not_ready=None,
        )
        self.assertEqual(cache.max_age_ns, 250_000_000)
        self.assertEqual(cache.max_skew_ns, 50_000_000)
        with self.assertRaisesRegex(ValueError, "image_max_age_ms"):
            policy_node.create_observation_cache(
                image_max_age_ms=0,
                image_max_skew_ms=50,
                on_not_ready=None,
            )

    def test_compressed_callback_preserves_arrival_time_before_decode(self):
        """JPEG decode time must not make a fresh ROS frame look older than raw."""
        node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
        try:
            message = CompressedImage()
            message.header.stamp.sec = 7
            message.header.stamp.nanosec = 11
            rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            def decode_with_cost(_message):
                # A real callback samples arrival time before this nonzero cost.
                policy_node.time.monotonic_ns()
                return rgb

            with (
                patch.object(node, "_decode_compressed_rgb", side_effect=decode_with_cost),
                patch.object(node, "_cache_rgb") as cache_rgb,
                patch.object(
                    policy_node.time, "monotonic_ns", side_effect=[100, 200]
                ),
            ):
                node._on_compressed_rgb(message, "wrist")

            cache_rgb.assert_called_once()
            args = cache_rgb.call_args.args
            kwargs = cache_rgb.call_args.kwargs
            self.assertIs(args[0], rgb)
            self.assertIs(args[1], message)
            self.assertEqual(args[2], "wrist")
            self.assertEqual(kwargs["received_monotonic_ns"], 100)
            self.assertIsInstance(kwargs["received_ros_ns"], int)
        finally:
            node.destroy_node()

    def test_rgb_cache_commits_only_an_exact_source_stamped_camera_pair(self):
        """Latest frames from different bridge ticks must never reach the controller."""
        node = policy_node.SmolVLAPolicyNode(models_dir=Path("models"))
        try:
            wrist = CompressedImage()
            wrist.header.stamp.sec = 10
            wrist.header.stamp.nanosec = 101_000_000
            external_old = CompressedImage()
            external_old.header.stamp.sec = 10
            external_old.header.stamp.nanosec = 34_000_000
            external = CompressedImage()
            external.header.stamp.sec = 10
            external.header.stamp.nanosec = 101_000_000
            wrist_image = np.zeros((480, 640, 3), dtype=np.uint8)
            old_image = np.ones((480, 640, 3), dtype=np.uint8)
            external_image = np.full((480, 640, 3), 2, dtype=np.uint8)

            with patch.object(
                policy_node, "ros_stamp_to_monotonic_ns", side_effect=[1_101, 1_034, 1_101]
            ):
                node._cache_rgb(
                    wrist_image, wrist, "wrist",
                    received_monotonic_ns=1_120, received_ros_ns=10_101_000_000,
                )
                node._cache_rgb(
                    old_image, external_old, "external",
                    received_monotonic_ns=1_130, received_ros_ns=10_034_000_000,
                )
                self.assertEqual(node.frames.latest_pair_ns(), 0)
                node._cache_rgb(
                    external_image, external, "external",
                    received_monotonic_ns=1_140, received_ros_ns=10_101_000_000,
                )

            observation = node.frames.snapshot(np.zeros(7, np.float32), 1_150)
            self.assertEqual(observation.cam1.captured_ns, 1_101)
            self.assertEqual(observation.cam2.captured_ns, 1_101)
            np.testing.assert_array_equal(observation.cam1.rgb, wrist_image)
            np.testing.assert_array_equal(observation.cam2.rgb, external_image)
        finally:
            node.destroy_node()

    def test_simulation_launch_passes_one_shared_observation_contract_to_both_nodes(self):
        launch_file = Path(__file__).parents[1] / "launch" / "simulation_policy.launch.py"
        text = launch_file.read_text()
        self.assertIn('package="smolvla_observation_relay"', text)
        self.assertIn('package="smolvla_policy_client"', text)
        self.assertIn('"observation_source": "shared_memory"', text)
        self.assertGreaterEqual(text.count('"robot_namespace": LaunchConfiguration('), 2)
        self.assertGreaterEqual(text.count('"image_transport": LaunchConfiguration('), 2)
        self.assertGreaterEqual(text.count('"shm_name": LaunchConfiguration('), 2)
        self.assertIn('"worker_startup_timeout_s": ParameterValue(', text)
        self.assertIn('DeclareLaunchArgument("worker_startup_timeout_s", default_value="180.0")', text)
        self.assertIn("OnProcessExit", text)


if __name__ == "__main__":
    unittest.main()
