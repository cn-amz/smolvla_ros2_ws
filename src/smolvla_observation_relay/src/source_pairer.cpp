#include "smolvla_observation_relay/source_pairer.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <tuple>

namespace smolvla_observation_relay {

SourceStampedRgbPairer::SourceStampedRgbPairer(
    const std::size_t max_pending_per_camera,
    const std::int64_t max_source_skew_ns)
    : max_pending_per_camera_(max_pending_per_camera),
      max_source_skew_ns_(max_source_skew_ns) {
  if (max_pending_per_camera_ == 0U) {
    throw std::invalid_argument("max_pending_per_camera must be positive");
  }
  if (max_source_skew_ns_ < 0) {
    throw std::invalid_argument("max_source_skew_ns must not be negative");
  }
}

std::optional<RgbPair> SourceStampedRgbPairer::update(
    const Camera camera, ImageFrame frame) {
  if (!frame.rgb) {
    throw std::invalid_argument("image frame must own RGB bytes");
  }
  auto & pending = camera == Camera::kWrist ? wrist_ : external_;
  pending.insert_or_assign(frame.source_ros_ns, std::move(frame));
  trim(pending);

  std::optional<std::pair<std::int64_t, std::int64_t>> selected;
  for (auto wrist = wrist_.rbegin(); wrist != wrist_.rend(); ++wrist) {
    if (external_.find(wrist->first) != external_.end()) {
      selected = std::make_pair(wrist->first, wrist->first);
      break;
    }
  }

  if (!selected) {
    std::tuple<std::int64_t, std::int64_t, std::int64_t, std::int64_t> best{};
    bool found = false;
    for (const auto & [wrist_source, wrist_frame] : wrist_) {
      (void)wrist_frame;
      for (const auto & [external_source, external_frame] : external_) {
        (void)external_frame;
        if (std::llabs(wrist_source - external_source) > max_source_skew_ns_) {
          continue;
        }
        const auto candidate = std::make_tuple(
            std::max(wrist_source, external_source),
            std::min(wrist_source, external_source), wrist_source, external_source);
        if (!found || candidate > best) {
          best = candidate;
          found = true;
        }
      }
    }
    if (!found) {
      return std::nullopt;
    }
    selected = std::make_pair(std::get<2>(best), std::get<3>(best));
  }

  const auto wrist_it = wrist_.find(selected->first);
  const auto external_it = external_.find(selected->second);
  RgbPair pair{wrist_it->second, external_it->second};
  consume_through(std::max(selected->first, selected->second));
  return pair;
}

void SourceStampedRgbPairer::trim(std::map<std::int64_t, ImageFrame> & pending) const {
  while (pending.size() > max_pending_per_camera_) {
    pending.erase(pending.begin());
  }
}

void SourceStampedRgbPairer::consume_through(const std::int64_t source_ns) {
  const auto erase_before_or_at = [source_ns](auto & pending) {
    pending.erase(pending.begin(), pending.upper_bound(source_ns));
  };
  erase_before_or_at(wrist_);
  erase_before_or_at(external_);
}

}  // namespace smolvla_observation_relay
