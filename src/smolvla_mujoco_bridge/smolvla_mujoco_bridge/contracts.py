"""Pure action contracts shared by the ROS bridge and its tests."""

from __future__ import annotations

import numpy as np


ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def validate_action(action: object) -> np.ndarray:
    """Return a finite seven-dimensional SmolVLA action as float32."""
    values = np.asarray(action, dtype=np.float32)
    if values.shape != (7,) or not np.all(np.isfinite(values)):
        raise ValueError("action must contain exactly seven finite values")
    return values


def split_action(action: object) -> tuple[np.ndarray, float]:
    """Split a valid action into six arm targets and clipped closedness."""
    values = validate_action(action)
    return values[:6].copy(), float(np.clip(values[6], 0.0, 1.0))
