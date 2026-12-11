import ctypes
import mmap
import os
from pathlib import Path
import unittest

import numpy as np

from smolvla_policy_client.ros_observation import SensorNotReady
from smolvla_policy_client.shared_observation import (
    HEADER_BYTES,
    IMAGE_BYTES,
    OBSERVATION_BYTES,
    ObservationHeaderV1,
    SharedMemoryObservationCache,
    shared_memory_name,
)


def write_v1_snapshot(
    path: Path,
    *,
    generation: int,
    ready: bool,
    captured_ns: int,
    now_ns: int,
) -> None:
    del now_ns
    header = ObservationHeaderV1()
    header.magic = 0x534D4F42
    header.abi_version = 1
    header.header_bytes = HEADER_BYTES
    header.total_bytes = OBSERVATION_BYTES
    header.flags = 1 if ready else 0
    header.generation = generation
    header.wrist_captured_monotonic_ns = captured_ns
    header.external_captured_monotonic_ns = captured_ns + 10
    header.wrist_received_monotonic_ns = captured_ns + 20
    header.external_received_monotonic_ns = captured_ns + 30
    header.joint_received_monotonic_ns = captured_ns + 40
    header.gripper_received_monotonic_ns = captured_ns + 50
    header.writer_pid = os.getpid()
    header.width = 640
    header.height = 480
    header.channels = 3
    for index, value in enumerate([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.5]):
        header.state[index] = value
    with path.open("w+b") as handle:
        handle.truncate(OBSERVATION_BYTES)
        with mmap.mmap(handle.fileno(), OBSERVATION_BYTES, access=mmap.ACCESS_WRITE) as mapped:
            mapped[:HEADER_BYTES] = ctypes.string_at(ctypes.addressof(header), HEADER_BYTES)
            mapped[HEADER_BYTES:HEADER_BYTES + IMAGE_BYTES] = bytes([17]) * IMAGE_BYTES
            mapped[HEADER_BYTES + IMAGE_BYTES:OBSERVATION_BYTES] = bytes([23]) * IMAGE_BYTES


class SharedMemoryObservationCacheTest(unittest.TestCase):
    def test_reader_copies_only_a_ready_complete_v1_snapshot(self):
        path = Path(self._testMethodName)
        try:
            write_v1_snapshot(
                path, generation=4, ready=True, captured_ns=900, now_ns=1_000)
            cache = SharedMemoryObservationCache.from_path(
                path, max_image_age_ns=200, max_image_skew_ns=50)
            try:
                observation = cache.snapshot(np.zeros(7, np.float32), now_ns=1_000)
                self.assertEqual(observation.cam1.rgb.shape, (480, 640, 3))
                self.assertEqual(int(observation.cam1.rgb[0, 0, 0]), 17)
                self.assertEqual(int(observation.cam2.rgb[0, 0, 0]), 23)
                self.assertGreater(cache.latest_pair_ns(), 0)
                np.testing.assert_allclose(
                    cache.current_state(now_ns=1_000),
                    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.5],
                )
            finally:
                cache.close()
        finally:
            path.unlink(missing_ok=True)

    def test_reader_rejects_stale_or_not_ready_segment(self):
        path = Path(self._testMethodName)
        try:
            write_v1_snapshot(
                path, generation=1, ready=False, captured_ns=1, now_ns=1)
            cache = SharedMemoryObservationCache.from_path(
                path, max_image_age_ns=100, max_image_skew_ns=50)
            try:
                with self.assertRaisesRegex(
                    SensorNotReady, "shared-memory observation is not ready"
                ):
                    cache.snapshot(np.zeros(7, np.float32), now_ns=1)
            finally:
                cache.close()

            write_v1_snapshot(
                path, generation=2, ready=True, captured_ns=1, now_ns=1)
            cache = SharedMemoryObservationCache.from_path(
                path, max_image_age_ns=100, max_image_skew_ns=50)
            try:
                with self.assertRaisesRegex(
                    SensorNotReady,
                    r"generation=2, captured_age_ns=199, received_age_ns=169",
                ):
                    cache.snapshot(np.zeros(7, np.float32), now_ns=200)
            finally:
                cache.close()
        finally:
            path.unlink(missing_ok=True)

    def test_namespace_name_matches_the_cpp_contract(self):
        self.assertEqual(shared_memory_name("/left/arm/"), "/smolvla_observation_left_arm")
        self.assertEqual(shared_memory_name(""), "/smolvla_observation_smolvla_sim")


if __name__ == "__main__":
    unittest.main()
