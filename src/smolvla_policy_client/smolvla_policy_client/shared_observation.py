"""Latest-only POSIX shared-memory observations written by the C++ ROS relay."""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .gello_imports import add_gello_root

add_gello_root()
from smolvla_edge_deploy.edge.autonomy_types import (  # noqa: E402
    CameraFrame,
    Observation,
    SensorNotReady,
)


OBSERVATION_MAGIC = 0x534D4F42  # "SMOB"; keep this equal to C++ ABI v1.
OBSERVATION_ABI_VERSION = 1
READY_FLAG = 1
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
IMAGE_CHANNELS = 3
IMAGE_BYTES = IMAGE_WIDTH * IMAGE_HEIGHT * IMAGE_CHANNELS


class ObservationHeaderV1(ctypes.Structure):
    """Byte-for-byte mirror of ``alignas(64) ObservationHeaderV1`` in C++."""

    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint16),
        ("header_bytes", ctypes.c_uint16),
        ("total_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
        ("wrist_captured_monotonic_ns", ctypes.c_int64),
        ("external_captured_monotonic_ns", ctypes.c_int64),
        ("wrist_received_monotonic_ns", ctypes.c_int64),
        ("external_received_monotonic_ns", ctypes.c_int64),
        ("joint_received_monotonic_ns", ctypes.c_int64),
        ("gripper_received_monotonic_ns", ctypes.c_int64),
        ("writer_pid", ctypes.c_int32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("channels", ctypes.c_uint32),
        ("state", ctypes.c_float * 7),
        # C++ gives the structure 64-byte alignment, yielding eight trailing
        # bytes after the naturally aligned 120-byte field layout.
        ("_trailing_padding", ctypes.c_uint8 * 8),
    ]


HEADER_BYTES = ctypes.sizeof(ObservationHeaderV1)
OBSERVATION_BYTES = HEADER_BYTES + 2 * IMAGE_BYTES
assert HEADER_BYTES == 128, "C++/Python shared-memory ABI layout drift"


def shared_memory_name(robot_namespace: str) -> str:
    """Return the C++ relay's stable, portable POSIX shared-memory name."""
    suffix_parts: list[str] = []
    current: list[str] = []
    for character in str(robot_namespace):
        if character.isascii() and character.isalnum():
            current.append(character)
        elif current:
            suffix_parts.append("".join(current))
            current = []
    if current:
        suffix_parts.append("".join(current))
    suffix = "_".join(suffix_parts) or "smolvla_sim"
    return f"/smolvla_observation_{suffix}"


@dataclass(frozen=True)
class _CachedObservation:
    generation: int
    wrist_rgb: np.ndarray
    external_rgb: np.ndarray
    wrist_captured_ns: int
    external_captured_ns: int
    wrist_received_ns: int
    external_received_ns: int
    joint_received_ns: int
    gripper_received_ns: int
    state: np.ndarray


class SharedMemoryObservationCache:
    """Nonblocking reader for the C++ latest-only shared-memory observation."""

    def __init__(
        self,
        shm_name: str,
        *,
        max_image_age_ns: int,
        max_image_skew_ns: int,
        state_max_age_ns: int = 1_000_000_000,
        state_max_skew_ns: int = 100_000_000,
        on_not_ready: Callable[[str], None] | None = None,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if not shm_name.startswith("/") or "/" in shm_name[1:]:
            raise ValueError("shm_name must be a single POSIX name beginning with '/'")
        self._path = Path("/dev/shm") / shm_name[1:]
        self._initialize(
            max_image_age_ns=max_image_age_ns,
            max_image_skew_ns=max_image_skew_ns,
            state_max_age_ns=state_max_age_ns,
            state_max_skew_ns=state_max_skew_ns,
            on_not_ready=on_not_ready,
            monotonic_ns=monotonic_ns,
        )

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        max_image_age_ns: int,
        max_image_skew_ns: int,
        state_max_age_ns: int = 1_000_000_000,
        state_max_skew_ns: int = 100_000_000,
        on_not_ready: Callable[[str], None] | None = None,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
    ) -> "SharedMemoryObservationCache":
        instance = cls.__new__(cls)
        instance._path = Path(path)
        instance._initialize(
            max_image_age_ns=max_image_age_ns,
            max_image_skew_ns=max_image_skew_ns,
            state_max_age_ns=state_max_age_ns,
            state_max_skew_ns=state_max_skew_ns,
            on_not_ready=on_not_ready,
            monotonic_ns=monotonic_ns,
        )
        return instance

    def _initialize(
        self,
        *,
        max_image_age_ns: int,
        max_image_skew_ns: int,
        state_max_age_ns: int,
        state_max_skew_ns: int,
        on_not_ready: Callable[[str], None] | None,
        monotonic_ns: Callable[[], int],
    ) -> None:
        if min(max_image_age_ns, max_image_skew_ns, state_max_age_ns, state_max_skew_ns) <= 0:
            raise ValueError("all shared-memory timing limits must be positive")
        self.max_age_ns = int(max_image_age_ns)
        self.max_skew_ns = int(max_image_skew_ns)
        self.state_max_age_ns = int(state_max_age_ns)
        self.state_max_skew_ns = int(state_max_skew_ns)
        self.monotonic_ns = monotonic_ns
        self.on_not_ready = on_not_ready
        self._fd: int | None = None
        self._mapping: mmap.mmap | None = None
        self._identity: tuple[int, int] | None = None
        self._cached: _CachedObservation | None = None

    def close(self) -> None:
        mapping, fd = self._mapping, self._fd
        self._mapping = None
        self._fd = None
        self._identity = None
        if mapping is not None:
            mapping.close()
        if fd is not None:
            os.close(fd)

    def latest_pair_ns(self) -> int:
        self._refresh()
        if self._cached is None:
            return 0
        return max(self._cached.wrist_received_ns, self._cached.external_received_ns)

    def current_state(self, now_ns: int | None = None) -> np.ndarray:
        self._refresh()
        current_ns = self.monotonic_ns() if now_ns is None else int(now_ns)
        cached = self._cached
        if cached is None or not self._valid_state(cached, current_ns):
            return np.full(7, np.nan, dtype=np.float32)
        return cached.state.copy()

    def snapshot(self, state: object, now_ns: int | None = None) -> Observation:
        self._refresh()
        current_ns = self.monotonic_ns() if now_ns is None else int(now_ns)
        cached = self._cached
        if cached is None:
            self._raise_not_ready("shared-memory observation is not ready")
        values = np.asarray(state, dtype=np.float32)
        if values.shape != (7,) or not np.all(np.isfinite(values)):
            self._raise_not_ready("invalid 7D robot state")
        captured_age_ns = current_ns - min(
            cached.wrist_captured_ns, cached.external_captured_ns)
        if captured_age_ns > self.max_age_ns:
            # Keep the pre-conversion source age and local receive age in the
            # fail-closed reason.  They distinguish a stopped relay from a
            # source-clock conversion anomaly without changing the freshness
            # decision itself.
            received_age_ns = current_ns - max(
                cached.wrist_received_ns, cached.external_received_ns)
            self._raise_not_ready(
                "shared-memory RGB observation is stale "
                f"(generation={cached.generation}, captured_age_ns={captured_age_ns}, "
                f"received_age_ns={received_age_ns})"
            )
        if abs(cached.wrist_captured_ns - cached.external_captured_ns) > self.max_skew_ns:
            self._raise_not_ready("shared-memory RGB cameras are not time paired")
        if not self._valid_state(cached, current_ns):
            self._raise_not_ready("shared-memory robot state is stale or not time paired")
        return Observation(
            cam1=CameraFrame(rgb=cached.wrist_rgb.copy(), captured_ns=cached.wrist_captured_ns),
            cam2=CameraFrame(rgb=cached.external_rgb.copy(), captured_ns=cached.external_captured_ns),
            state=values.copy(),
            observed_ns=max(cached.wrist_received_ns, cached.external_received_ns),
        )

    def _refresh(self) -> None:
        if not self._ensure_mapping():
            self._cached = None
            return
        assert self._fd is not None and self._mapping is not None
        try:
            fcntl.flock(self._fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            # A concurrent C++ writer is copying; retain the last private
            # observation and retry from the next controller tick.
            return
        try:
            header = ObservationHeaderV1.from_buffer_copy(self._mapping[:HEADER_BYTES])
            if not self._valid_header(header):
                self._cached = None
                return
            if self._cached is not None and self._cached.generation == int(header.generation):
                return
            wrist = np.frombuffer(
                self._mapping, dtype=np.uint8, count=IMAGE_BYTES, offset=HEADER_BYTES
            ).copy().reshape(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)
            external = np.frombuffer(
                self._mapping,
                dtype=np.uint8,
                count=IMAGE_BYTES,
                offset=HEADER_BYTES + IMAGE_BYTES,
            ).copy().reshape(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)
            self._cached = _CachedObservation(
                generation=int(header.generation),
                wrist_rgb=wrist,
                external_rgb=external,
                wrist_captured_ns=int(header.wrist_captured_monotonic_ns),
                external_captured_ns=int(header.external_captured_monotonic_ns),
                wrist_received_ns=int(header.wrist_received_monotonic_ns),
                external_received_ns=int(header.external_received_monotonic_ns),
                joint_received_ns=int(header.joint_received_monotonic_ns),
                gripper_received_ns=int(header.gripper_received_monotonic_ns),
                state=np.asarray(header.state, dtype=np.float32).copy(),
            )
        finally:
            fcntl.flock(self._fd, fcntl.LOCK_UN)

    def _ensure_mapping(self) -> bool:
        try:
            stat = self._path.stat()
        except FileNotFoundError:
            self.close()
            return False
        identity = (stat.st_dev, stat.st_ino)
        if self._mapping is not None and self._identity == identity:
            return True
        self.close()
        try:
            fd = os.open(self._path, os.O_RDONLY)
            if os.fstat(fd).st_size < OBSERVATION_BYTES:
                os.close(fd)
                return False
            self._fd = fd
            self._mapping = mmap.mmap(fd, OBSERVATION_BYTES, access=mmap.ACCESS_READ)
            self._identity = identity
            return True
        except FileNotFoundError:
            return False
        except OSError:
            self.close()
            return False

    @staticmethod
    def _valid_header(header: ObservationHeaderV1) -> bool:
        return (
            header.magic == OBSERVATION_MAGIC
            and header.abi_version == OBSERVATION_ABI_VERSION
            and header.header_bytes == HEADER_BYTES
            and header.total_bytes == OBSERVATION_BYTES
            and bool(header.flags & READY_FLAG)
            and header.width == IMAGE_WIDTH
            and header.height == IMAGE_HEIGHT
            and header.channels == IMAGE_CHANNELS
        )

    def _valid_state(self, cached: _CachedObservation, current_ns: int) -> bool:
        return bool(
            np.all(np.isfinite(cached.state))
            and current_ns - min(cached.joint_received_ns, cached.gripper_received_ns)
            <= self.state_max_age_ns
            and abs(cached.joint_received_ns - cached.gripper_received_ns)
            <= self.state_max_skew_ns
        )

    def _raise_not_ready(self, reason: str) -> None:
        if self.on_not_ready is not None:
            self.on_not_ready(reason)
        raise SensorNotReady(reason)
