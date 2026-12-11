import unittest

import cv2
import numpy as np
from rclpy.qos import ReliabilityPolicy

from smolvla_mujoco_bridge import bridge_node


class BridgeImageTransportTest(unittest.TestCase):
    def test_jpeg_encoder_round_trips_rgb_for_ros_transport(self):
        """Catches an encoder that sends BGR bytes or non-JPEG payloads."""
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[:, :320] = (255, 0, 0)
        rgb[:, 320:] = (0, 255, 0)

        payload = bridge_node.encode_rgb_jpeg(rgb, quality=95)
        decoded_bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)

        self.assertEqual(decoded_rgb.shape, (480, 640, 3))
        self.assertLess(
            np.abs(decoded_rgb.astype(np.int16) - rgb.astype(np.int16)).mean(),
            3.0,
        )

    def test_camera_topic_selects_standard_raw_or_compressed_names(self):
        """Catches a bridge/client topic mismatch that silently drops all frames."""
        self.assertEqual(
            bridge_node.camera_topic("wrist", "raw"), "camera/wrist/image_raw")
        self.assertEqual(
            bridge_node.camera_topic("external", "jpeg"),
            "camera/external/image_compressed",
        )
        with self.assertRaises(ValueError):
            bridge_node.camera_topic("wrist", "invalid")

    def test_jpeg_camera_qos_is_reliable_but_raw_keeps_legacy_best_effort(self):
        """Small JPEG frames must not randomly lose one member of an RGB pair."""
        self.assertEqual(
            bridge_node.camera_qos("jpeg").reliability,
            ReliabilityPolicy.RELIABLE,
        )
        self.assertEqual(
            bridge_node.camera_qos("raw").reliability,
            ReliabilityPolicy.BEST_EFFORT,
        )


if __name__ == "__main__":
    unittest.main()
