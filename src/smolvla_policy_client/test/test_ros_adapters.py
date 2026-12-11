import unittest

import numpy as np

from smolvla_policy_client.ros_backend import RosActionBackend
from smolvla_policy_client.ros_observation import (
    RgbFrame,
    RosObservationCache,
    SensorNotReady,
    SourceStampedRgbPairer,
    ros_stamp_to_monotonic_ns,
)


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class RosAdaptersTest(unittest.TestCase):
    def test_cache_rejects_unpaired_images(self):
        reasons = []
        cache = RosObservationCache(
            monotonic_ns=lambda: 100, on_not_ready=reasons.append)
        cache.update_wrist(np.zeros((480, 640, 3), np.uint8), received_ns=90)

        with self.assertRaises(SensorNotReady):
            cache.snapshot(np.zeros(7, np.float32), 100)
        self.assertEqual(reasons, ["waiting for both RGB cameras"])

    def test_cache_rejects_unpaired_images_without_callback(self):
        cache = RosObservationCache(monotonic_ns=lambda: 100)
        cache.update_wrist(np.zeros((480, 640, 3), np.uint8), received_ns=90)

        with self.assertRaises(SensorNotReady):
            cache.snapshot(np.zeros(7, np.float32), 100)

    def test_cache_returns_existing_observation_for_fresh_image_pair(self):
        cache = RosObservationCache(monotonic_ns=lambda: 1_000)
        cache.update_wrist(np.zeros((480, 640, 3), np.uint8), received_ns=980)
        cache.update_external(np.ones((480, 640, 3), np.uint8), received_ns=990)

        observation = cache.snapshot(np.arange(7, dtype=np.float32), 1_000)

        self.assertEqual(observation.cam1.captured_ns, 980)
        self.assertEqual(observation.cam2.captured_ns, 990)
        self.assertEqual(observation.observed_ns, 990)
        self.assertEqual(cache.latest_pair_ns(), 990)
        np.testing.assert_allclose(observation.state, np.arange(7, dtype=np.float32))

    def test_cache_pairs_source_timestamps_despite_delayed_second_callback(self):
        """A late ROS callback must not make a simultaneous camera pair unsynchronized."""
        cache = RosObservationCache(monotonic_ns=lambda: 1_100, max_age_ns=250)
        cache.update_wrist(
            np.zeros((480, 640, 3), np.uint8),
            captured_ns=900,
            received_ns=1_000,
        )
        cache.update_external(
            np.ones((480, 640, 3), np.uint8),
            captured_ns=910,
            received_ns=1_100,
        )

        observation = cache.snapshot(np.zeros(7, dtype=np.float32), 1_100)

        self.assertEqual(observation.cam1.captured_ns, 900)
        self.assertEqual(observation.cam2.captured_ns, 910)
        self.assertEqual(observation.observed_ns, 1_100)
        self.assertEqual(cache.latest_pair_ns(), 1_100)

    def test_source_stamped_pairer_never_mixes_latest_frames_from_two_ticks(self):
        """A delayed camera must match its own source stamp, not the other latest frame."""
        pairer = SourceStampedRgbPairer(max_pending_per_camera=3)
        wrist_101 = RgbFrame(
            image=np.zeros((480, 640, 3), np.uint8),
            captured_ns=1_010,
            received_ns=1_020,
        )
        external_100 = RgbFrame(
            image=np.ones((480, 640, 3), np.uint8),
            captured_ns=1_000,
            received_ns=1_030,
        )
        external_101 = RgbFrame(
            image=np.full((480, 640, 3), 2, np.uint8),
            captured_ns=1_010,
            received_ns=1_040,
        )

        self.assertIsNone(
            pairer.update("wrist", source_ns=101_000_000, frame=wrist_101))
        self.assertIsNone(
            pairer.update("external", source_ns=34_000_000, frame=external_100))
        paired = pairer.update("external", source_ns=101_000_000, frame=external_101)

        self.assertIsNotNone(paired)
        wrist, external = paired
        self.assertIs(wrist, wrist_101)
        self.assertIs(external, external_101)
        cache = RosObservationCache(monotonic_ns=lambda: 1_050)
        cache.update_pair(wrist, external)
        observation = cache.snapshot(np.zeros(7, np.float32), 1_050)
        self.assertEqual(observation.cam1.captured_ns, 1_010)
        self.assertEqual(observation.cam2.captured_ns, 1_010)

    def test_source_stamped_pairer_tolerates_one_missing_30hz_frame_within_skew_limit(self):
        """One BEST_EFFORT drop must use the existing 50 ms skew allowance, not go stale."""
        pairer = SourceStampedRgbPairer(max_pending_per_camera=3)
        wrist = RgbFrame(
            image=np.zeros((480, 640, 3), np.uint8),
            captured_ns=1_033_000_000,
            received_ns=1_034_000_000,
        )
        external = RgbFrame(
            image=np.ones((480, 640, 3), np.uint8),
            captured_ns=1_000_000_000,
            received_ns=1_035_000_000,
        )

        self.assertIsNone(
            pairer.update("wrist", source_ns=1_033_000_000, frame=wrist))
        paired = pairer.update(
            "external", source_ns=1_000_000_000, frame=external)

        self.assertIsNotNone(paired)
        self.assertIs(paired[0], wrist)
        self.assertIs(paired[1], external)

    def test_ros_stamp_maps_to_monotonic_capture_time(self):
        captured_ns = ros_stamp_to_monotonic_ns(
            source_ros_ns=5_000,
            received_ros_ns=5_080,
            received_monotonic_ns=1_000,
        )

        self.assertEqual(captured_ns, 920)

    def test_backend_publishes_six_joints_and_one_closedness(self):
        trajectory_publisher = FakePublisher()
        gripper_publisher = FakePublisher()
        backend = RosActionBackend(trajectory_publisher, gripper_publisher)

        outcome = backend.step(np.arange(6), 127.5)

        self.assertTrue(outcome.ok)
        self.assertEqual(list(trajectory_publisher.messages[-1].points[0].positions),
                         [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(gripper_publisher.messages[-1].data, 0.5)

    def test_step_rejects_invalid_gripper_before_publishing_any_target(self):
        for invalid in (np.nan, np.inf, None, "bad"):
            with self.subTest(gripper=invalid):
                arm, gripper = FakePublisher(), FakePublisher()
                backend = RosActionBackend(arm, gripper)
                backend.engage(np.ones(6))

                outcome = backend.step(np.arange(6), invalid)

                self.assertFalse(outcome.ok)
                self.assertEqual(arm.messages, [])
                self.assertEqual(gripper.messages, [])
                np.testing.assert_array_equal(backend.last_safe_joint_target, np.ones(6))

    def test_hold_rejects_invalid_explicit_gripper_before_publishing_any_target(self):
        for invalid in (np.nan, np.inf, "bad"):
            with self.subTest(gripper=invalid):
                arm, gripper = FakePublisher(), FakePublisher()
                backend = RosActionBackend(arm, gripper)
                backend.engage(np.ones(6))

                with self.assertRaises(ValueError):
                    backend.hold(np.arange(6), invalid)

                self.assertEqual(arm.messages, [])
                self.assertEqual(gripper.messages, [])
                np.testing.assert_array_equal(backend.last_safe_joint_target, np.ones(6))

    def test_invalid_joints_do_not_publish_gripper(self):
        for joints in ([0, 1], [0, 1, 2, 3, 4, np.nan]):
            for method in ("step", "hold"):
                with self.subTest(joints=joints, method=method):
                    arm, gripper = FakePublisher(), FakePublisher()
                    backend = RosActionBackend(arm, gripper)
                    backend.engage(np.ones(6))
                    if method == "step":
                        self.assertFalse(backend.step(joints, 100).ok)
                    else:
                        with self.assertRaises(ValueError):
                            backend.hold(joints, 100)
                    self.assertEqual(arm.messages, [])
                    self.assertEqual(gripper.messages, [])
                    np.testing.assert_array_equal(backend.last_safe_joint_target, np.ones(6))

    def test_hold_without_gripper_keeps_arm_only_heartbeat(self):
        arm, gripper = FakePublisher(), FakePublisher()
        backend = RosActionBackend(arm, gripper)

        self.assertTrue(backend.hold(np.arange(6)))

        self.assertEqual(len(arm.messages), 1)
        self.assertEqual(gripper.messages, [])
        np.testing.assert_array_equal(backend.last_safe_joint_target, np.arange(6))

    def test_backend_keeps_gripper_clipping_for_step_and_hold(self):
        for method in ("step", "hold"):
            for ctrl, expected in ((-10, 0.0), (127.5, 0.5), (300, 1.0)):
                with self.subTest(method=method, ctrl=ctrl):
                    arm, gripper = FakePublisher(), FakePublisher()
                    backend = RosActionBackend(arm, gripper)

                    getattr(backend, method)(np.arange(6), ctrl)

                    self.assertEqual(len(arm.messages), 1)
                    self.assertEqual(gripper.messages[-1].data, expected)


if __name__ == "__main__":
    unittest.main()
