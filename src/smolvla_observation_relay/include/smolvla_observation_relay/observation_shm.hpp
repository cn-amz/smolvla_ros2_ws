#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace smolvla_observation_relay {

constexpr std::uint32_t kObservationMagic = 0x534D4F42U;  // "SMOB"
constexpr std::uint16_t kObservationAbiVersion = 1U;
constexpr std::uint32_t kReadyFlag = 1U;
constexpr std::uint32_t kImageWidth = 640U;
constexpr std::uint32_t kImageHeight = 480U;
constexpr std::uint32_t kImageChannels = 3U;
constexpr std::size_t kImageBytes =
    static_cast<std::size_t>(kImageWidth) * kImageHeight * kImageChannels;

struct alignas(64) ObservationHeaderV1 {
  std::uint32_t magic;
  std::uint16_t abi_version;
  std::uint16_t header_bytes;
  std::uint32_t total_bytes;
  std::uint32_t flags;
  std::uint64_t generation;
  std::int64_t wrist_captured_monotonic_ns;
  std::int64_t external_captured_monotonic_ns;
  std::int64_t wrist_received_monotonic_ns;
  std::int64_t external_received_monotonic_ns;
  std::int64_t joint_received_monotonic_ns;
  std::int64_t gripper_received_monotonic_ns;
  std::int32_t writer_pid;
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t channels;
  float state[7];
};

static_assert(sizeof(ObservationHeaderV1) == 128U);
static_assert(alignof(ObservationHeaderV1) == 64U);

constexpr std::size_t kObservationBytes = sizeof(ObservationHeaderV1) + 2U * kImageBytes;

struct ObservationSnapshot {
  std::array<std::uint8_t, kImageBytes> wrist_rgb{};
  std::array<std::uint8_t, kImageBytes> external_rgb{};
  std::int64_t wrist_captured_monotonic_ns{};
  std::int64_t external_captured_monotonic_ns{};
  std::int64_t wrist_received_monotonic_ns{};
  std::int64_t external_received_monotonic_ns{};
  std::int64_t joint_received_monotonic_ns{};
  std::int64_t gripper_received_monotonic_ns{};
  std::array<float, 7> state{};
};

std::string sanitize_namespace_to_shm_name(const std::string & robot_namespace);

class SharedObservationWriter {
 public:
  explicit SharedObservationWriter(std::string shm_name);
  ~SharedObservationWriter();

  SharedObservationWriter(const SharedObservationWriter &) = delete;
  SharedObservationWriter & operator=(const SharedObservationWriter &) = delete;

  void write(const ObservationSnapshot & snapshot);
  void clear_ready();
  void unlink();

  const std::string & shm_name() const { return shm_name_; }

 private:
  void lock_exclusive() const;
  void unlock() const;

  std::string shm_name_;
  int fd_{-1};
  void * mapping_{nullptr};
  ObservationHeaderV1 * header_{nullptr};
  std::uint8_t * wrist_rgb_{nullptr};
  std::uint8_t * external_rgb_{nullptr};
};

}  // namespace smolvla_observation_relay
