import unittest
import importlib.util
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rclpy
from launch import LaunchContext
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters

from smolvla_mujoco_bridge.bridge_node import (
    BridgeStageTiming,
    MuJoCoFruitBridge,
)


DEFAULT_EXTERNAL_CAMERA_CALIBRATION = Path(
    "/home/kaly-guo/CodeSpcae/gello_teleop/"
    "calibration/external_20260729/calibration_result.json"
)


class FakeScene:
    def __init__(self):
        self.reset_state = np.array([-1, -2, -3, -4, 5, 6, 0.25], dtype=np.float32)

    def state(self):
        return np.zeros(7, dtype=np.float32)

    def reset(self):
        return self.reset_state.copy()


class InterruptingScene(FakeScene):
    def __init__(self):
        super().__init__()
        self.closed = False

    def step(self, action):
        del action
        raise KeyboardInterrupt

    def close(self):
        self.closed = True


class CapturingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class MuJoCoFruitBridgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = MuJoCoFruitBridge(scene=FakeScene(), robot_namespace="contract_test")

    def tearDown(self):
        self.node.destroy_node()

    def test_joint_target_replaces_only_the_latest_six_joint_target(self):
        self.node.receive_joint_target([0, 1, 2, 3, 4, 5])
        self.node.receive_joint_target([6, 7, 8, 9, 10, 11])

        np.testing.assert_allclose(self.node.latest_action()[:6], [6, 7, 8, 9, 10, 11])

    def test_executor_runs_ready_work_on_spin_thread_without_pool_handoff(self):
        from smolvla_mujoco_bridge import bridge_node
        factory = getattr(bridge_node, 'create_bridge_executor', None)
        self.assertTrue(callable(factory), 'bridge needs an explicit executor factory')
        executor = factory()
        seen = []
        try:
            executor.add_node(self.node)
            executor.create_task(lambda: seen.append(threading.get_ident()))
            executor.spin_once(timeout_sec=1.0)
            self.assertEqual(seen, [threading.get_ident()])
        finally:
            executor.shutdown()

    def test_ros_context_shutdown_exits_background_spin_cleanly(self):
        from smolvla_mujoco_bridge import bridge_node
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        spin = getattr(bridge_node, 'spin_bridge_executor', None)
        self.assertTrue(callable(spin), 'background spin must handle ROS shutdown')
        context = Context()
        context.init()
        executor = SingleThreadedExecutor(context=context)
        errors = []
        started = threading.Event()
        executor.create_task(started.set)
        def run():
            try:
                spin(executor)
            except BaseException as exc:
                errors.append(exc)
        thread = threading.Thread(target=run)
        thread.start()
        try:
            self.assertTrue(started.wait(1.0))
            context.shutdown()
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
        finally:
            executor.shutdown()
            thread.join(timeout=2.0)

    def test_invalid_joint_target_does_not_replace_last_valid_target(self):
        self.node.receive_joint_target([0, 1, 2, 3, 4, 5])

        self.assertFalse(self.node.receive_joint_target([0, 1]))
        np.testing.assert_allclose(self.node.latest_action()[:6], [0, 1, 2, 3, 4, 5])

    def test_reset_seeds_the_held_action_from_the_reset_state(self):
        scene = FakeScene()
        node = MuJoCoFruitBridge(scene=scene, robot_namespace="reset_test")
        try:
            node.receive_joint_target([0, 0, 0, 0, 0, 0])
            node.initialize_scene()
            np.testing.assert_allclose(node.latest_action(), scene.reset_state)
        finally:
            node.destroy_node()

    def test_stage_timing_reports_count_mean_and_max_then_resets(self):
        timing = BridgeStageTiming()
        timing.add("rgb_pair", 10_000_000)
        timing.add("rgb_pair", 30_000_000)
        timing.add("viewer", 5_000_000)

        report = timing.snapshot_and_reset()

        self.assertEqual(report["rgb_pair"], (2, 20_000_000, 30_000_000))
        self.assertEqual(report["viewer"], (1, 5_000_000, 5_000_000))
        self.assertEqual(timing.snapshot_and_reset(), {})

    def test_timing_percentiles_are_bounded_but_window_totals_are_complete(self):
        timing = BridgeStageTiming(sample_capacity=3)
        for value in (100_000_000, 1_000_000, 2_000_000, 3_000_000):
            timing.add("tick_work", value)

        report = timing.snapshot_details_and_reset()["tick_work"]

        self.assertEqual(report["count"], 4)
        self.assertEqual(report["mean_ns"], 26_500_000)
        self.assertEqual(report["max_ns"], 100_000_000)
        self.assertEqual(report["sample_count"], 3)
        self.assertEqual(report["sample_capacity"], 3)
        self.assertEqual(report["p50_ns"], 2_000_000)
        self.assertEqual(report["p95_ns"], 2_900_000)
        self.assertEqual(report["p99_ns"], 2_980_000)
        self.assertEqual(report["work_budget_overruns"], 1)
        self.assertEqual(timing.snapshot_details_and_reset(), {})

    def test_timing_counts_only_work_strictly_above_ten_ms_as_overrun(self):
        timing = BridgeStageTiming()
        for value in (9_000_000, 10_000_000, 10_000_001):
            timing.add("tick_work", value)
        timing.add("image_gap", 40_000_000)

        report = timing.snapshot_details_and_reset()

        self.assertEqual(report["tick_work"]["work_budget_overruns"], 1)
        self.assertNotIn("work_budget_overruns", report["image_gap"])
        self.assertEqual(timing.snapshot_and_reset(), {})

    def test_timing_rejects_nonpositive_sample_capacity(self):
        for capacity in (0, -1):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                BridgeStageTiming(sample_capacity=capacity)

    def test_timing_log_uses_actual_window_time_for_rtf(self):
        self.node._timing_log_period_ns = 1_000_000_000
        self.node._next_timing_log_ns = 2_000_000_000
        self.node._timing_window_started_ns = 1_000_000_000
        for _ in range(50):
            self.node._timing.add("step", 11_000_000)
            self.node._timing.add("tick_work", 12_000_000)

        with patch.object(self.node, "get_logger") as logger:
            self.node._maybe_log_timing(3_000_000_000)

        message = logger.return_value.info.call_args.args[0]
        self.assertIn("window_wall_s=2.000", message)
        self.assertIn("sim_s=0.500", message)
        self.assertIn("rtf=0.250", message)
        self.assertIn("work_budget_overruns=50/50", message)
        self.assertIn("p95=12.0ms", message)
        self.assertIn("samples=50/2048", message)
        self.assertEqual(self.node._timing.snapshot_and_reset(), {})

    def test_compressed_images_keep_the_shared_source_stamp_for_pairing(self):
        wrist_publisher = CapturingPublisher()
        external_publisher = CapturingPublisher()
        self.node._wrist_publisher = wrist_publisher
        self.node._external_publisher = external_publisher
        self.node._publish_images(
            np.zeros((480, 640, 3), dtype=np.uint8),
            np.full((480, 640, 3), 255, dtype=np.uint8),
        )

        self.assertEqual(len(wrist_publisher.messages), 1)
        self.assertEqual(len(external_publisher.messages), 1)
        wrist_stamp = wrist_publisher.messages[0].header.stamp
        external_stamp = external_publisher.messages[0].header.stamp
        self.assertGreater(wrist_stamp.sec * 1_000_000_000 + wrist_stamp.nanosec, 0)
        self.assertEqual(wrist_stamp.sec, external_stamp.sec)
        self.assertEqual(wrist_stamp.nanosec, external_stamp.nanosec)

    def test_launch_coerces_integer_period_argument_to_float(self):
        launch_file = Path(__file__).parents[1] / "launch" / "mujoco_bridge.launch.py"
        spec = importlib.util.spec_from_file_location("mujoco_bridge_launch", launch_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        node = next(
            entity for entity in module.generate_launch_description().entities
            if isinstance(entity, Node)
        )
        context = LaunchContext()
        for name, value in {
            "robot_namespace": "smolvla_sim",
            "scene_path": "scene.xml",
            "gello_root": "/tmp/gello",
            "viewer": "false",
            "seed": "-1",
            "domain_randomization": "false",
            "action_watchdog_ms": "200",
            "timing_log_period_s": "1",
            "image_transport": "jpeg",
            "jpeg_quality": "95",
            "banana_model": "ycb",
            "pad_sliding_friction": "1",
            "external_camera_calibration": str(DEFAULT_EXTERNAL_CAMERA_CALIBRATION),
        }.items():
            context.launch_configurations[name] = value

        parameters = evaluate_parameters(context, node._Node__parameters)

        self.assertIsInstance(parameters[0]["timing_log_period_s"], float)
        self.assertEqual(parameters[0]["timing_log_period_s"], 1.0)
        self.assertEqual(parameters[0]["image_transport"], "jpeg")
        self.assertEqual(parameters[0]["jpeg_quality"], 95)
        self.assertEqual(parameters[0]["banana_model"], "ycb")
        self.assertIsInstance(parameters[0]["pad_sliding_friction"], float)
        self.assertEqual(parameters[0]["pad_sliding_friction"], 1.0)
        self.assertEqual(
            parameters[0]["external_camera_calibration"],
            str(DEFAULT_EXTERNAL_CAMERA_CALIBRATION),
        )

    def test_launch_selects_soft_scene_and_persistent_runtime(self):
        from launch.actions import DeclareLaunchArgument
        launch_file = Path(__file__).parents[1] / "launch" / "mujoco_bridge.launch.py"
        spec = importlib.util.spec_from_file_location("soft_bridge_launch", launch_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        declarations = {e.name: e for e in module.generate_launch_description().entities
                        if isinstance(e, DeclareLaunchArgument)}
        context = LaunchContext()
        default = lambda name: ''.join(v.perform(context) for v in declarations[name].default_value)
        self.assertEqual(default('banana_model'), 'ycb_soft')
        self.assertTrue(default('bridge_python').endswith('/.venv-mujoco313/bin/python'))

    def test_bridge_passes_default_external_camera_calibration_to_scene(self):
        with patch("smolvla_mujoco_bridge.bridge_node.FruitScene", return_value=FakeScene()) as scene:
            node = MuJoCoFruitBridge(robot_namespace="calibration_test")
        try:
            self.assertIn("external_camera_calibration", scene.call_args.kwargs)
            self.assertEqual(
                scene.call_args.kwargs["external_camera_calibration"],
                str(DEFAULT_EXTERNAL_CAMERA_CALIBRATION),
            )
        finally:
            node.destroy_node()

    def test_run_closes_mujoco_scene_when_interrupted(self):
        scene = InterruptingScene()
        node = MuJoCoFruitBridge(scene=scene, robot_namespace="interrupt_test")
        try:
            with self.assertRaises(KeyboardInterrupt):
                node.run()
            self.assertTrue(scene.closed)
        finally:
            node.destroy_node()


if __name__ == "__main__":
    unittest.main()
