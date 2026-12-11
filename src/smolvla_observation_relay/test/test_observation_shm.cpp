#include "smolvla_observation_relay/observation_shm.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/file.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <string>

#include <gtest/gtest.h>

namespace smolvla_observation_relay {
namespace {

std::string unique_shm_name() {
  return "/smolvla_observation_test_" + std::to_string(::getpid());
}

class ObservationShmTest : public ::testing::Test {
 protected:
  void TearDown() override {
    ::shm_unlink(name_.c_str());
  }

  std::string name_{unique_shm_name()};
};

TEST(ObservationShmNaming, sanitizesNamespacesToStablePosixNames) {
  EXPECT_EQ(sanitize_namespace_to_shm_name("left_arm"),
            "/smolvla_observation_left_arm");
  EXPECT_EQ(sanitize_namespace_to_shm_name("/left/arm/"),
            "/smolvla_observation_left_arm");
  EXPECT_EQ(sanitize_namespace_to_shm_name(""),
            "/smolvla_observation_smolvla_sim");
}

TEST_F(ObservationShmTest, writesAReadySnapshotReadableAcrossShmOpen) {
  SharedObservationWriter writer(name_);
  ObservationSnapshot snapshot{};
  snapshot.wrist_rgb.fill(17U);
  snapshot.external_rgb.fill(29U);
  snapshot.wrist_captured_monotonic_ns = 1000;
  snapshot.external_captured_monotonic_ns = 1001;
  snapshot.wrist_received_monotonic_ns = 1010;
  snapshot.external_received_monotonic_ns = 1011;
  snapshot.joint_received_monotonic_ns = 1020;
  snapshot.gripper_received_monotonic_ns = 1021;
  snapshot.state = {-1.0F, -2.0F, -3.0F, -4.0F, -5.0F, -6.0F, 0.5F};
  writer.write(snapshot);

  const int fd = ::shm_open(name_.c_str(), O_RDONLY, 0);
  ASSERT_GE(fd, 0) << std::strerror(errno);
  ASSERT_EQ(::flock(fd, LOCK_SH), 0) << std::strerror(errno);
  void *const mapped = ::mmap(nullptr, kObservationBytes, PROT_READ, MAP_SHARED, fd, 0);
  ASSERT_NE(mapped, MAP_FAILED) << std::strerror(errno);
  const auto *const header = static_cast<const ObservationHeaderV1 *>(mapped);

  EXPECT_EQ(header->magic, kObservationMagic);
  EXPECT_EQ(header->abi_version, kObservationAbiVersion);
  EXPECT_EQ(header->header_bytes, sizeof(ObservationHeaderV1));
  EXPECT_EQ(header->total_bytes, kObservationBytes);
  EXPECT_NE(header->flags & kReadyFlag, 0U);
  EXPECT_EQ(header->generation, 1U);
  EXPECT_EQ(header->width, kImageWidth);
  EXPECT_EQ(header->height, kImageHeight);
  EXPECT_EQ(header->channels, kImageChannels);
  EXPECT_FLOAT_EQ(header->state[6], 0.5F);
  const auto *const wrist = reinterpret_cast<const std::uint8_t *>(mapped) + sizeof(*header);
  const auto *const external = wrist + kImageBytes;
  EXPECT_EQ(wrist[0], 17U);
  EXPECT_EQ(external[0], 29U);

  ASSERT_EQ(::munmap(mapped, kObservationBytes), 0);
  ASSERT_EQ(::flock(fd, LOCK_UN), 0);
  ASSERT_EQ(::close(fd), 0);
}

TEST_F(ObservationShmTest, clearingReadyMakesSegmentInvalidWithoutDestroyingPayload) {
  SharedObservationWriter writer(name_);
  ObservationSnapshot snapshot{};
  snapshot.state = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  writer.write(snapshot);
  writer.clear_ready();

  const int fd = ::shm_open(name_.c_str(), O_RDONLY, 0);
  ASSERT_GE(fd, 0) << std::strerror(errno);
  void *const mapped = ::mmap(nullptr, kObservationBytes, PROT_READ, MAP_SHARED, fd, 0);
  ASSERT_NE(mapped, MAP_FAILED) << std::strerror(errno);
  const auto *const header = static_cast<const ObservationHeaderV1 *>(mapped);
  EXPECT_EQ(header->flags & kReadyFlag, 0U);
  EXPECT_EQ(header->magic, kObservationMagic);
  ASSERT_EQ(::munmap(mapped, kObservationBytes), 0);
  ASSERT_EQ(::close(fd), 0);
}

}  // namespace
}  // namespace smolvla_observation_relay
