#pragma once

#include "smolvla_observation_relay/source_pairer.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace smolvla_observation_relay {

// Holds only local copies of the newest paired images and 7D robot state.  The
// relay serializes calls to this class, so it deliberately has no mutex.
class LatestObservationAssembler {
 public:
  LatestObservationAssembler(std::int64_t image_max_skew_ns,
                             std::int64_t state_max_age_ns,
                             std::int64_t state_max_skew_ns);

  // Returns true exactly when this image completes a bounded RGB pair.
  bool update_image(Camera camera, ImageFrame frame);
  void update_joint(std::array<float, 6> joints, std::int64_t received_monotonic_ns);
  void update_gripper(float closedness, std::int64_t received_monotonic_ns);

  std::optional<std::int64_t> latest_pair_source_skew_ns() const;

  // Returns a coherent snapshot only when image pair and state are both valid.
  std::optional<ObservationSnapshot> snapshot(std::int64_t now_monotonic_ns) const;

 private:
  SourceStampedRgbPairer pairer_;
  std::int64_t state_max_age_ns_;
  std::int64_t state_max_skew_ns_;
  std::optional<RgbPair> pair_;
  std::optional<std::array<float, 6>> joints_;
  std::optional<float> gripper_;
  std::int64_t joint_received_monotonic_ns_{0};
  std::int64_t gripper_received_monotonic_ns_{0};
};

}  // namespace smolvla_observation_relay
