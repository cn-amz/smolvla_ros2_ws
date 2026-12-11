#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include <sensor_msgs/msg/joint_state.hpp>

namespace smolvla_observation_relay {

inline constexpr std::array<const char *, 6> kArmJointNames = {
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"};

std::optional<std::array<float, 6>> extract_arm_joints(
    const sensor_msgs::msg::JointState & message);

std::int64_t source_to_monotonic_ns(std::int64_t source_ros_ns,
                                    std::int64_t received_system_ns,
                                    std::int64_t received_monotonic_ns);

}  // namespace smolvla_observation_relay
