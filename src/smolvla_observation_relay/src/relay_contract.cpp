#include "smolvla_observation_relay/relay_contract.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>

namespace smolvla_observation_relay {

std::optional<std::array<float, 6>> extract_arm_joints(
    const sensor_msgs::msg::JointState & message) {
  if (message.name.size() != kArmJointNames.size() ||
      message.position.size() != kArmJointNames.size()) {
    return std::nullopt;
  }
  std::array<float, 6> joints{};
  std::array<bool, 6> seen{};
  for (std::size_t source_index = 0; source_index < message.name.size(); ++source_index) {
    const auto name = std::string_view(message.name[source_index]);
    const auto target = std::find_if(
        kArmJointNames.begin(), kArmJointNames.end(), [name](const char * expected) {
          return name == expected;
        });
    if (target == kArmJointNames.end()) {
      return std::nullopt;
    }
    const auto target_index = static_cast<std::size_t>(target - kArmJointNames.begin());
    const auto position = static_cast<float>(message.position[source_index]);
    if (seen[target_index] || !std::isfinite(position)) {
      return std::nullopt;
    }
    seen[target_index] = true;
    joints[target_index] = position;
  }
  if (!std::all_of(seen.begin(), seen.end(), [](const bool value) { return value; })) {
    return std::nullopt;
  }
  return joints;
}

std::int64_t source_to_monotonic_ns(const std::int64_t source_ros_ns,
                                    const std::int64_t received_system_ns,
                                    const std::int64_t received_monotonic_ns) {
  const auto transport_ns = std::max<std::int64_t>(0, received_system_ns - source_ros_ns);
  return received_monotonic_ns - transport_ns;
}

}  // namespace smolvla_observation_relay
