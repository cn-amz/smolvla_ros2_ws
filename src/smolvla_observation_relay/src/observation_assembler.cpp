#include "smolvla_observation_relay/observation_assembler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace smolvla_observation_relay {

LatestObservationAssembler::LatestObservationAssembler(
    const std::int64_t image_max_skew_ns,
    const std::int64_t state_max_age_ns,
    const std::int64_t state_max_skew_ns)
    : pairer_(3U, image_max_skew_ns),
      state_max_age_ns_(state_max_age_ns),
      state_max_skew_ns_(state_max_skew_ns) {
  if (state_max_age_ns_ < 0 || state_max_skew_ns_ < 0) {
    throw std::invalid_argument("state limits must not be negative");
  }
}

bool LatestObservationAssembler::update_image(const Camera camera, ImageFrame frame) {
  const auto completed_pair = pairer_.update(camera, std::move(frame));
  if (!completed_pair) {
    return false;
  }
  pair_ = completed_pair;
  return true;
}

void LatestObservationAssembler::update_joint(
    std::array<float, 6> joints, const std::int64_t received_monotonic_ns) {
  const bool valid = std::all_of(joints.begin(), joints.end(), [](const float value) {
    return std::isfinite(value);
  });
  if (!valid || received_monotonic_ns <= 0) {
    joints_.reset();
    joint_received_monotonic_ns_ = 0;
    return;
  }
  joints_ = joints;
  joint_received_monotonic_ns_ = received_monotonic_ns;
}

void LatestObservationAssembler::update_gripper(
    const float closedness, const std::int64_t received_monotonic_ns) {
  if (!std::isfinite(closedness) || received_monotonic_ns <= 0) {
    gripper_.reset();
    gripper_received_monotonic_ns_ = 0;
    return;
  }
  gripper_ = std::clamp(closedness, 0.0F, 1.0F);
  gripper_received_monotonic_ns_ = received_monotonic_ns;
}

std::optional<std::int64_t> LatestObservationAssembler::latest_pair_source_skew_ns() const {
  if (!pair_) {
    return std::nullopt;
  }
  return static_cast<std::int64_t>(std::llabs(
      pair_->wrist.source_ros_ns - pair_->external.source_ros_ns));
}

std::optional<ObservationSnapshot> LatestObservationAssembler::snapshot(
    const std::int64_t now_monotonic_ns) const {
  if (!pair_ || !joints_ || !gripper_ || now_monotonic_ns <= 0) {
    return std::nullopt;
  }
  if (now_monotonic_ns - joint_received_monotonic_ns_ > state_max_age_ns_ ||
      now_monotonic_ns - gripper_received_monotonic_ns_ > state_max_age_ns_ ||
      std::llabs(joint_received_monotonic_ns_ - gripper_received_monotonic_ns_) >
          state_max_skew_ns_) {
    return std::nullopt;
  }

  ObservationSnapshot snapshot;
  snapshot.wrist_rgb = *pair_->wrist.rgb;
  snapshot.external_rgb = *pair_->external.rgb;
  snapshot.wrist_captured_monotonic_ns = pair_->wrist.captured_monotonic_ns;
  snapshot.external_captured_monotonic_ns = pair_->external.captured_monotonic_ns;
  snapshot.wrist_received_monotonic_ns = pair_->wrist.received_monotonic_ns;
  snapshot.external_received_monotonic_ns = pair_->external.received_monotonic_ns;
  snapshot.joint_received_monotonic_ns = joint_received_monotonic_ns_;
  snapshot.gripper_received_monotonic_ns = gripper_received_monotonic_ns_;
  std::copy(joints_->begin(), joints_->end(), snapshot.state.begin());
  snapshot.state[6] = *gripper_;
  return snapshot;
}

}  // namespace smolvla_observation_relay
