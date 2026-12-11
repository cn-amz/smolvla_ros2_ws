"""Latest-only ROS image cache using existing SmolVLA observation types."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .gello_imports import add_gello_root

add_gello_root()
from smolvla_edge_deploy.edge.autonomy_types import (  # noqa: E402
    CameraFrame,
    Observation,
    SensorNotReady,
)


def ros_stamp_to_monotonic_ns(
    *,
    source_ros_ns: int,
    received_ros_ns: int,
    received_monotonic_ns: int,
) -> int:
    """Map a same-host ROS source stamp into the local monotonic clock domain."""
    transport_ns = max(0, int(received_ros_ns) - int(source_ros_ns))
    return int(received_monotonic_ns) - transport_ns


@dataclass(frozen=True)
class RgbFrame:
    """One locally decoded RGB frame and its capture/availability timestamps."""

    image: np.ndarray
    captured_ns: int
    received_ns: int


class SourceStampedRgbPairer:
    """Pair exact source ticks, then use only the existing bounded skew allowance."""

    def __init__(
        self,
        *,
        max_pending_per_camera: int = 3,
        max_source_skew_ns: int = 50_000_000,
    ) -> None:
        if max_pending_per_camera <= 0:
            raise ValueError("max_pending_per_camera must be positive")
        if max_source_skew_ns < 0:
            raise ValueError("max_source_skew_ns must not be negative")
        self._max_pending_per_camera = int(max_pending_per_camera)
        self._max_source_skew_ns = int(max_source_skew_ns)
        self._pending: dict[str, dict[int, RgbFrame]] = {
            "wrist": {},
            "external": {},
        }
        self._lock = threading.Lock()

    def update(
        self,
        camera: str,
        *,
        source_ns: int,
        frame: RgbFrame,
    ) -> tuple[RgbFrame, RgbFrame] | None:
        """Store a camera frame and return the newest exact source-stamped pair."""
        if camera not in self._pending:
            raise ValueError("camera must be 'wrist' or 'external'")
        source = int(source_ns)
        with self._lock:
            pending = self._pending[camera]
            pending[source] = frame
            self._trim(pending)
            exact_sources = self._pending["wrist"].keys() & self._pending["external"].keys()
            if exact_sources:
                wrist_source = external_source = max(exact_sources)
            else:
                candidates = [
                    (min(wrist_source, external_source), max(wrist_source, external_source),
                     wrist_source, external_source)
                    for wrist_source in self._pending["wrist"]
                    for external_source in self._pending["external"]
                    if abs(wrist_source - external_source) <= self._max_source_skew_ns
                ]
                if not candidates:
                    return None
                _, _, wrist_source, external_source = max(candidates)
            wrist = self._pending["wrist"][wrist_source]
            external = self._pending["external"][external_source]
            consumed_through = max(wrist_source, external_source)
            for values in self._pending.values():
                for stale_source in tuple(values):
                    if stale_source <= consumed_through:
                        del values[stale_source]
            return wrist, external

    def _trim(self, pending: dict[int, RgbFrame]) -> None:
        while len(pending) > self._max_pending_per_camera:
            del pending[min(pending)]


class RosObservationCache:
    """Pair fresh ROS RGB images without buffering an image backlog.

    Pairing and age use source capture times.  ``observed_ns`` is the time at
    which both locally decoded images are available to the controller.
    """

    def __init__(self, *, monotonic_ns=time.monotonic_ns,
                 max_age_ns: int = 100_000_000,
                 max_skew_ns: int = 50_000_000,
                 on_not_ready: Callable[[str], None] | None = None) -> None:
        self.monotonic_ns = monotonic_ns
        self.max_age_ns = int(max_age_ns)
        self.max_skew_ns = int(max_skew_ns)
        self.on_not_ready = on_not_ready
        self._lock = threading.Lock()
        self._wrist: tuple[np.ndarray, int, int] | None = None
        self._external: tuple[np.ndarray, int, int] | None = None

    def update_wrist(
        self,
        image: object,
        *,
        captured_ns: int | None = None,
        received_ns: int | None = None,
    ) -> None:
        self._update("_wrist", image, captured_ns, received_ns)

    def update_external(
        self,
        image: object,
        *,
        captured_ns: int | None = None,
        received_ns: int | None = None,
    ) -> None:
        self._update("_external", image, captured_ns, received_ns)

    def update_pair(self, wrist: RgbFrame, external: RgbFrame) -> None:
        """Atomically publish a source-stamped camera pair to the controller."""
        wrist_array = self._validate_image(wrist.image)
        external_array = self._validate_image(external.image)
        with self._lock:
            self._wrist = (
                wrist_array.copy(),
                int(wrist.captured_ns),
                int(wrist.received_ns),
            )
            self._external = (
                external_array.copy(),
                int(external.captured_ns),
                int(external.received_ns),
            )

    def snapshot(self, state: object, now_ns: int | None = None) -> Observation:
        current_ns = self.monotonic_ns() if now_ns is None else int(now_ns)
        values = np.asarray(state, dtype=np.float32)
        if values.shape != (7,) or not np.all(np.isfinite(values)):
            self._raise_not_ready("invalid 7D robot state")
        with self._lock:
            wrist = self._wrist
            external = self._external
        if wrist is None or external is None:
            self._raise_not_ready("waiting for both RGB cameras")
        wrist_image, wrist_captured_ns, wrist_received_ns = wrist
        external_image, external_captured_ns, external_received_ns = external
        if current_ns - min(wrist_captured_ns, external_captured_ns) > self.max_age_ns:
            self._raise_not_ready("ROS RGB observation is stale")
        if abs(wrist_captured_ns - external_captured_ns) > self.max_skew_ns:
            self._raise_not_ready("ROS RGB cameras are not time paired")
        observed_ns = max(wrist_received_ns, external_received_ns)
        return Observation(
            cam1=CameraFrame(rgb=wrist_image, captured_ns=wrist_captured_ns),
            cam2=CameraFrame(rgb=external_image, captured_ns=external_captured_ns),
            state=values.copy(),
            observed_ns=observed_ns,
        )

    def latest_pair_ns(self) -> int:
        """Timestamp of the newest complete camera pair, or zero if incomplete."""
        with self._lock:
            if self._wrist is None or self._external is None:
                return 0
            return max(self._wrist[2], self._external[2])

    def _update(
        self,
        attribute: str,
        image: object,
        captured_ns: int | None,
        received_ns: int | None,
    ) -> None:
        array = self._validate_image(image)
        received = self.monotonic_ns() if received_ns is None else int(received_ns)
        captured = received if captured_ns is None else int(captured_ns)
        with self._lock:
            setattr(self, attribute, (array.copy(), captured, received))

    @staticmethod
    def _validate_image(image: object) -> np.ndarray:
        array = np.asarray(image)
        if array.shape != (480, 640, 3) or array.dtype != np.uint8:
            raise ValueError("ROS image must be uint8 RGB (480, 640, 3)")
        return array

    def _raise_not_ready(self, reason: str) -> None:
        if self.on_not_ready is not None:
            self.on_not_ready(reason)
        raise SensorNotReady(reason)
