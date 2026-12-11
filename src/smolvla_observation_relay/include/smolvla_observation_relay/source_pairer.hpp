#pragma once

#include "smolvla_observation_relay/observation_shm.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>

namespace smolvla_observation_relay {

using RgbImage = std::array<std::uint8_t, kImageBytes>;

enum class Camera { kWrist, kExternal };

struct ImageFrame {
  std::shared_ptr<const RgbImage> rgb;
  std::int64_t source_ros_ns{};
  std::int64_t captured_monotonic_ns{};
  std::int64_t received_monotonic_ns{};
};

struct RgbPair {
  ImageFrame wrist;
  ImageFrame external;
};

class SourceStampedRgbPairer {
 public:
  SourceStampedRgbPairer(std::size_t max_pending_per_camera,
                         std::int64_t max_source_skew_ns);

  std::optional<RgbPair> update(Camera camera, ImageFrame frame);

 private:
  void trim(std::map<std::int64_t, ImageFrame> & pending) const;
  void consume_through(std::int64_t source_ns);

  std::size_t max_pending_per_camera_;
  std::int64_t max_source_skew_ns_;
  std::map<std::int64_t, ImageFrame> wrist_;
  std::map<std::int64_t, ImageFrame> external_;
};

}  // namespace smolvla_observation_relay
