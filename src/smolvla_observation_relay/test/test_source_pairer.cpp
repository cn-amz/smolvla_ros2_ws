#include "smolvla_observation_relay/source_pairer.hpp"

#include <gtest/gtest.h>

namespace smolvla_observation_relay {
namespace {

ImageFrame frame_at(std::int64_t source_ns) {
  return ImageFrame{
      .rgb = std::make_shared<RgbImage>(),
      .source_ros_ns = source_ns,
      .captured_monotonic_ns = source_ns + 100,
      .received_monotonic_ns = source_ns + 200,
  };
}

TEST(SourceStampedRgbPairer, prefersExactSourceTimestampOverFallback) {
  SourceStampedRgbPairer pairer(/*max_pending_per_camera=*/3, /*max_source_skew_ns=*/50'000'000);
  EXPECT_FALSE(pairer.update(Camera::kWrist, frame_at(100'000'000)));
  ASSERT_TRUE(pairer.update(Camera::kExternal, frame_at(100'000'000)));
  const auto pair = pairer.update(Camera::kWrist, frame_at(200'000'000));
  EXPECT_FALSE(pair);
  const auto exact = pairer.update(Camera::kExternal, frame_at(200'000'000));
  ASSERT_TRUE(exact);
  EXPECT_EQ(exact->wrist.source_ros_ns, 200'000'000);
  EXPECT_EQ(exact->external.source_ros_ns, 200'000'000);
}

TEST(SourceStampedRgbPairer, rejectsFramesBeyondConfiguredSourceSkew) {
  SourceStampedRgbPairer pairer(/*max_pending_per_camera=*/3, /*max_source_skew_ns=*/50'000'000);
  EXPECT_FALSE(pairer.update(Camera::kWrist, frame_at(100'000'000)));
  EXPECT_FALSE(pairer.update(Camera::kExternal, frame_at(151'000'000)));
}

TEST(SourceStampedRgbPairer, usesOneDropped30HzFrameOnlyWithinExistingSkewBudget) {
  SourceStampedRgbPairer pairer(/*max_pending_per_camera=*/3, /*max_source_skew_ns=*/50'000'000);
  EXPECT_FALSE(pairer.update(Camera::kWrist, frame_at(100'000'000)));
  const auto pair = pairer.update(Camera::kExternal, frame_at(133'333'333));
  ASSERT_TRUE(pair);
  EXPECT_EQ(pair->wrist.source_ros_ns, 100'000'000);
  EXPECT_EQ(pair->external.source_ros_ns, 133'333'333);
}

}  // namespace
}  // namespace smolvla_observation_relay
