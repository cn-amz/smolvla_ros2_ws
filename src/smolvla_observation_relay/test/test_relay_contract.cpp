#include "smolvla_observation_relay/relay_contract.hpp"

#include <gtest/gtest.h>

namespace smolvla_observation_relay {
namespace {

TEST(RelayContract, mapsNamedUrJointsAndSameHostCaptureTime) {
  sensor_msgs::msg::JointState message;
  message.name = {
      "wrist_2_joint", "shoulder_pan_joint", "wrist_3_joint",
      "elbow_joint", "wrist_1_joint", "shoulder_lift_joint"};
  message.position = {5.0, 0.0, 6.0, 2.0, 4.0, 1.0};

  const auto joints = extract_arm_joints(message);
  ASSERT_TRUE(joints);
  EXPECT_EQ(*joints, (std::array<float, 6>{0.0F, 1.0F, 2.0F, 4.0F, 5.0F, 6.0F}));
  EXPECT_EQ(source_to_monotonic_ns(
                /*source_ros_ns=*/900, /*received_system_ns=*/1'000,
                /*received_monotonic_ns=*/2'000),
            1'900);
  EXPECT_EQ(source_to_monotonic_ns(
                /*source_ros_ns=*/1'100, /*received_system_ns=*/1'000,
                /*received_monotonic_ns=*/2'000),
            2'000);
}

TEST(RelayContract, rejectsMissingDuplicateOrNonFiniteUrJoints) {
  sensor_msgs::msg::JointState message;
  message.name = {"shoulder_pan_joint"};
  message.position = {0.0};
  EXPECT_FALSE(extract_arm_joints(message));

  message.name = {
      "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
      "wrist_1_joint", "wrist_2_joint", "wrist_2_joint"};
  message.position = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
  EXPECT_FALSE(extract_arm_joints(message));
}

}  // namespace
}  // namespace smolvla_observation_relay
