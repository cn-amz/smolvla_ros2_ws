#include "smolvla_observation_relay/observation_shm.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace smolvla_observation_relay {
namespace {

std::system_error system_error(const char * operation) {
  return {errno, std::generic_category(), operation};
}

bool finite_state(const std::array<float, 7> & state) {
  return std::all_of(state.begin(), state.end(), [](float value) {
    return std::isfinite(value);
  });
}

}  // namespace

std::string sanitize_namespace_to_shm_name(const std::string & robot_namespace) {
  std::string suffix;
  bool needs_separator = false;
  for (const unsigned char character : robot_namespace) {
    if ((character >= 'a' && character <= 'z') ||
        (character >= 'A' && character <= 'Z') ||
        (character >= '0' && character <= '9')) {
      if (needs_separator && !suffix.empty()) {
        suffix.push_back('_');
      }
      suffix.push_back(static_cast<char>(character));
      needs_separator = false;
    } else if (!suffix.empty()) {
      needs_separator = true;
    }
  }
  if (suffix.empty()) {
    suffix = "smolvla_sim";
  }
  return "/smolvla_observation_" + suffix;
}

SharedObservationWriter::SharedObservationWriter(std::string shm_name)
    : shm_name_(std::move(shm_name)) {
  if (shm_name_.empty() || shm_name_.front() != '/' || shm_name_.find('/', 1U) != std::string::npos) {
    throw std::invalid_argument("shared-memory name must be a single POSIX name beginning with '/'");
  }
  fd_ = ::shm_open(shm_name_.c_str(), O_CREAT | O_RDWR, S_IRUSR | S_IWUSR);
  if (fd_ < 0) {
    throw system_error("shm_open");
  }
  try {
    if (::ftruncate(fd_, static_cast<off_t>(kObservationBytes)) != 0) {
      throw system_error("ftruncate");
    }
    mapping_ = ::mmap(nullptr, kObservationBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (mapping_ == MAP_FAILED) {
      mapping_ = nullptr;
      throw system_error("mmap");
    }
    header_ = static_cast<ObservationHeaderV1 *>(mapping_);
    wrist_rgb_ = reinterpret_cast<std::uint8_t *>(mapping_) + sizeof(ObservationHeaderV1);
    external_rgb_ = wrist_rgb_ + kImageBytes;
    lock_exclusive();
    std::memset(mapping_, 0, kObservationBytes);
    header_->magic = kObservationMagic;
    header_->abi_version = kObservationAbiVersion;
    header_->header_bytes = sizeof(ObservationHeaderV1);
    header_->total_bytes = static_cast<std::uint32_t>(kObservationBytes);
    header_->writer_pid = static_cast<std::int32_t>(::getpid());
    header_->width = kImageWidth;
    header_->height = kImageHeight;
    header_->channels = kImageChannels;
    unlock();
  } catch (...) {
    if (mapping_ != nullptr) {
      ::munmap(mapping_, kObservationBytes);
    }
    ::close(fd_);
    fd_ = -1;
    throw;
  }
}

SharedObservationWriter::~SharedObservationWriter() {
  if (mapping_ != nullptr) {
    ::munmap(mapping_, kObservationBytes);
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
}

void SharedObservationWriter::lock_exclusive() const {
  if (::flock(fd_, LOCK_EX) != 0) {
    throw system_error("flock LOCK_EX");
  }
}

void SharedObservationWriter::unlock() const {
  if (::flock(fd_, LOCK_UN) != 0) {
    throw system_error("flock LOCK_UN");
  }
}

void SharedObservationWriter::write(const ObservationSnapshot & snapshot) {
  if (!finite_state(snapshot.state)) {
    throw std::invalid_argument("shared-memory observation state must be finite");
  }
  lock_exclusive();
  try {
    const std::uint64_t next_generation = header_->generation + 1U;
    header_->flags = 0U;
    std::memcpy(wrist_rgb_, snapshot.wrist_rgb.data(), kImageBytes);
    std::memcpy(external_rgb_, snapshot.external_rgb.data(), kImageBytes);
    header_->wrist_captured_monotonic_ns = snapshot.wrist_captured_monotonic_ns;
    header_->external_captured_monotonic_ns = snapshot.external_captured_monotonic_ns;
    header_->wrist_received_monotonic_ns = snapshot.wrist_received_monotonic_ns;
    header_->external_received_monotonic_ns = snapshot.external_received_monotonic_ns;
    header_->joint_received_monotonic_ns = snapshot.joint_received_monotonic_ns;
    header_->gripper_received_monotonic_ns = snapshot.gripper_received_monotonic_ns;
    std::copy(snapshot.state.begin(), snapshot.state.end(), header_->state);
    header_->generation = next_generation;
    header_->flags = kReadyFlag;
    unlock();
  } catch (...) {
    unlock();
    throw;
  }
}

void SharedObservationWriter::clear_ready() {
  lock_exclusive();
  try {
    header_->flags &= ~kReadyFlag;
    unlock();
  } catch (...) {
    unlock();
    throw;
  }
}

void SharedObservationWriter::unlink() {
  if (::shm_unlink(shm_name_.c_str()) != 0 && errno != ENOENT) {
    throw system_error("shm_unlink");
  }
}

}  // namespace smolvla_observation_relay
