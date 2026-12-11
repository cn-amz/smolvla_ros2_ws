"""ROS action publisher implementing the existing controller backend shape."""

from __future__ import annotations

import numpy as np
from std_msgs.msg import Float32
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .gello_imports import add_gello_root

add_gello_root()
from teleop.real.backends import BackendStepResult  # noqa: E402


ARM_JOINT_NAMES = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)


class RosActionBackend:
    """Publish immediate absolute joint targets and gripper closedness."""

    is_real = False
    name = "ros_simulation"

    def __init__(self, trajectory_publisher, gripper_publisher) -> None:
        self._trajectory_publisher = trajectory_publisher
        self._gripper_publisher = gripper_publisher
        self.last_safe_joint_target: np.ndarray | None = None

    def connect(self):
        return True

    def get_current_joints(self):
        if self.last_safe_joint_target is None:
            return np.zeros(6, dtype=np.float64)
        return self.last_safe_joint_target.copy()

    def engage(self, joints):
        self.last_safe_joint_target = self._validate_joints(joints)

    def disengage(self):
        return None

    def start_loop(self):
        return None

    def hold(self, joints, gripper_ctrl=None):
        target = self._validate_joints(joints)
        closedness = (None if gripper_ctrl is None
                      else self._validate_gripper(gripper_ctrl))
        self._publish_joints(target)
        if gripper_ctrl is not None:
            self._publish_gripper(closedness)
        return True

    def step(self, joints, gripper_ctrl):
        try:
            target = self._validate_joints(joints)
            closedness = self._validate_gripper(gripper_ctrl)
        except ValueError as exc:
            return BackendStepResult(False, str(exc))
        # Validate the complete command before either ROS publish. The two
        # publications remain separate DDS messages, not a transport transaction.
        self._publish_joints(target)
        self._publish_gripper(closedness)
        return BackendStepResult(
            True, "published", gripper_applied=True,
            gripper_applied_ctrl=closedness * 255.0,
            filtered_joint_target=target,
        )

    def close(self):
        return None

    def _publish_joints(self, target: np.ndarray) -> np.ndarray:
        message = JointTrajectory()
        message.joint_names = list(ARM_JOINT_NAMES)
        point = JointTrajectoryPoint()
        point.positions = target.astype(float).tolist()
        message.points = [point]
        self._trajectory_publisher.publish(message)
        self.last_safe_joint_target = target.copy()
        return target

    def _publish_gripper(self, closedness: float) -> float:
        message = Float32()
        message.data = closedness
        self._gripper_publisher.publish(message)
        return closedness

    @staticmethod
    def _validate_gripper(gripper_ctrl) -> float:
        try:
            ctrl = float(gripper_ctrl)
        except (TypeError, ValueError) as exc:
            raise ValueError("gripper control must be finite") from exc
        if not np.isfinite(ctrl):
            raise ValueError("gripper control must be finite")
        return float(np.clip(ctrl / 255.0, 0.0, 1.0))

    @staticmethod
    def _validate_joints(joints) -> np.ndarray:
        target = np.asarray(joints, dtype=np.float64)
        if target.shape != (6,) or not np.all(np.isfinite(target)):
            raise ValueError("joint target must contain six finite values")
        return target.copy()
