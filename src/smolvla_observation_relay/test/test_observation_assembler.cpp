#include "smolvla_observation_relay/observation_assembler.hpp"

#include <gtest/gtest.h>

namespace smolvla_observation_relay {
namespace {

ImageFrame frame_at(std::int64_t source_ns) {
  auto image = std::make_shared<RgbImage>();
  image->fill(42U);
  return ImageFrame{
      .rgb = image,
      .source_ros_ns = source_ns,
      .captured_monotonic_ns = source_ns + 10,
      .received_monotonic_ns = source_ns + 20,
  };
}

TEST(ObservationAssembler, publishesOnlyWhenPairAndFresh7DStateAreAvailable) {
  LatestObservationAssembler assembler(
      /*image_max_skew_ns=*/50'000'000,
      /*state_max_age_ns=*/1'000'000'000,
      /*state_max_skew_ns=*/100'000'000);
  EXPECT_FALSE(assembler.update_image(Camera::kWrist, frame_at(1'000'000'000)));
  EXPECT_TRUE(assembler.update_image(Camera::kExternal, frame_at(1'000'000'000)));
  ASSERT_TRUE(assembler.latest_pair_source_skew_ns());
  EXPECT_EQ(*assembler.latest_pair_source_skew_ns(), 0);
  assembler.update_joint({-1.0F, -2.0F, -3.0F, -4.0F, -5.0F, -6.0F}, 1'000'000'050);
  assembler.update_gripper(0.5F, 1'000'000'060);

  const auto snapshot = assembler.snapshot(1'100'000'000);
  ASSERT_TRUE(snapshot);
  EXPECT_EQ(snapshot->wrist_rgb[0], 42U);
  EXPECT_FLOAT_EQ(snapshot->state[0], -1.0F);
  EXPECT_FLOAT_EQ(snapshot->state[6], 0.5F);
}

TEST(ObservationAssembler, rejectsStateThatIsTooOldOrMutuallySkewed) {
  LatestObservationAssembler assembler(
      /*image_max_skew_ns=*/50'000'000,
      /*state_max_age_ns=*/1'000'000'000,
      /*state_max_skew_ns=*/100'000'000);
  assembler.update_image(Camera::kWrist, frame_at(1'000'000'000));
  assembler.update_image(Camera::kExternal, frame_at(1'000'000'000));
  assembler.update_joint({0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F}, 1'000'000'000);
  assembler.update_gripper(0.0F, 1'200'000'001);

  EXPECT_FALSE(assembler.snapshot(1'200'000'001));
  assembler.update_gripper(0.0F, 1'000'000'020);
  EXPECT_FALSE(assembler.snapshot(2'100'000'001));
}

TEST(ObservationAssembler, retainsTheLastCompletePairUntilAnotherPairCompletes) {
  LatestObservationAssembler assembler(
      /*image_max_skew_ns=*/50'000'000,
      /*state_max_age_ns=*/1'000'000'000,
      /*state_max_skew_ns=*/100'000'000);
  assembler.update_image(Camera::kWrist, frame_at(1'000'000'000));
  ASSERT_TRUE(assembler.update_image(Camera::kExternal, frame_at(1'000'000'000)));
  assembler.update_joint({0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F}, 1'000'000'050);
  assembler.update_gripper(0.0F, 1'000'000'060);

  EXPECT_FALSE(assembler.update_image(Camera::kWrist, frame_at(1'033'000'000)));
  EXPECT_TRUE(assembler.snapshot(1'033'000'100));
}

}  // namespace
}  // namespace smolvla_observation_relay
