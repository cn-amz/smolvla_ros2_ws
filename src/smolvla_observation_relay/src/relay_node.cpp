#include "smolvla_observation_relay/image_codec.hpp"
#include "smolvla_observation_relay/flow_trace.hpp"
#include "smolvla_observation_relay/observation_assembler.hpp"
#include "smolvla_observation_relay/observation_shm.hpp"
#include "smolvla_observation_relay/relay_contract.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float32.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

namespace smolvla_observation_relay {
namespace {

constexpr std::int64_t kNanosecondsPerSecond = 1'000'000'000LL;

std::int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::int64_t system_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}

std::int64_t stamp_to_ns(const builtin_interfaces::msg::Time & stamp) {
  return static_cast<std::int64_t>(stamp.sec) * kNanosecondsPerSecond +
         static_cast<std::int64_t>(stamp.nanosec);
}

std::string camera_topic(const std::string & camera, const std::string & image_transport) {
  if (image_transport == "jpeg") {
    return "camera/" + camera + "/image_compressed";
  }
  if (image_transport == "raw") {
    return "camera/" + camera + "/image_raw";
  }
  throw std::invalid_argument("image_transport must be 'jpeg' or 'raw'");
}

struct RelayTiming {
  std::uint64_t input_count{0};
  std::uint64_t pair_count{0};
  std::uint64_t write_count{0};
  std::int64_t input_gap_sum_ns{0};
  std::int64_t input_gap_max_ns{0};
  std::int64_t source_skew_sum_ns{0};
  std::int64_t source_skew_max_ns{0};
  std::int64_t write_max_ns{0};
  std::int64_t last_input_ns{0};

  void record_input(const std::int64_t received_ns) {
    if (last_input_ns > 0) {
      const auto gap = received_ns - last_input_ns;
      input_gap_sum_ns += gap;
      input_gap_max_ns = std::max(input_gap_max_ns, gap);
    }
    last_input_ns = received_ns;
    ++input_count;
  }

  void record_pair(const std::int64_t source_skew_ns) {
    source_skew_sum_ns += source_skew_ns;
    source_skew_max_ns = std::max(source_skew_max_ns, source_skew_ns);
    ++pair_count;
  }

  void record_write(const std::int64_t elapsed_ns) {
    ++write_count;
    write_max_ns = std::max(write_max_ns, elapsed_ns);
  }
};

}  // namespace

class ObservationRelayNode final : public rclcpp::Node {
 public:
  ObservationRelayNode()
      : Node("smolvla_observation_relay") {
    declare_parameter<std::string>("robot_namespace", "smolvla_sim");
    declare_parameter<std::string>("image_transport", "jpeg");
    declare_parameter<std::string>("shm_name", "");
    declare_parameter<std::int64_t>("image_max_skew_ms", 50);
    declare_parameter<std::int64_t>("state_max_age_ms", 1000);
    declare_parameter<std::int64_t>("state_max_skew_ms", 100);
    declare_parameter<double>("timing_log_period_s", 0.0);

    robot_namespace_ = get_parameter("robot_namespace").as_string();
    while (!robot_namespace_.empty() && robot_namespace_.front() == '/') {
      robot_namespace_.erase(robot_namespace_.begin());
    }
    while (!robot_namespace_.empty() && robot_namespace_.back() == '/') {
      robot_namespace_.pop_back();
    }
    if (robot_namespace_.empty()) {
      throw std::invalid_argument("robot_namespace must not be empty");
    }
    image_transport_ = get_parameter("image_transport").as_string();
    // Validate before creating a subscription with an invalid suffix.
    static_cast<void>(camera_topic("wrist", image_transport_));
    const auto image_max_skew_ms = get_parameter("image_max_skew_ms").as_int();
    const auto state_max_age_ms = get_parameter("state_max_age_ms").as_int();
    const auto state_max_skew_ms = get_parameter("state_max_skew_ms").as_int();
    if (image_max_skew_ms <= 0 || state_max_age_ms <= 0 || state_max_skew_ms <= 0) {
      throw std::invalid_argument("observation timing limits must be positive");
    }
    assembler_ = std::make_unique<LatestObservationAssembler>(
        image_max_skew_ms * 1'000'000LL,
        state_max_age_ms * 1'000'000LL,
        state_max_skew_ms * 1'000'000LL);
    auto configured_shm_name = get_parameter("shm_name").as_string();
    if (configured_shm_name.empty()) {
      configured_shm_name = sanitize_namespace_to_shm_name(robot_namespace_);
    }
    writer_ = std::make_unique<SharedObservationWriter>(configured_shm_name);

    const auto topic = [this](const std::string & suffix) {
      return "/" + robot_namespace_ + "/" + suffix;
    };
    const auto state_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
    const auto image_qos = image_transport_ == "jpeg"
        ? rclcpp::QoS(rclcpp::KeepLast(1)).reliable()
        : rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
    joint_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
        topic("observation/joint_states"), state_qos,
        [this](const sensor_msgs::msg::JointState::SharedPtr message) {
          on_joint_state(*message);
        });
    gripper_subscription_ = create_subscription<std_msgs::msg::Float32>(
        topic("observation/gripper_closedness"), state_qos,
        [this](const std_msgs::msg::Float32::SharedPtr message) {
          on_gripper(*message);
        });
    if (image_transport_ == "jpeg") {
      wrist_compressed_subscription_ = create_subscription<sensor_msgs::msg::CompressedImage>(
          topic(camera_topic("wrist", image_transport_)), image_qos,
          [this](const sensor_msgs::msg::CompressedImage::SharedPtr message) {
            on_compressed_image(Camera::kWrist, *message);
          });
      external_compressed_subscription_ = create_subscription<sensor_msgs::msg::CompressedImage>(
          topic(camera_topic("external", image_transport_)), image_qos,
          [this](const sensor_msgs::msg::CompressedImage::SharedPtr message) {
            on_compressed_image(Camera::kExternal, *message);
          });
    } else {
      wrist_raw_subscription_ = create_subscription<sensor_msgs::msg::Image>(
          topic(camera_topic("wrist", image_transport_)), image_qos,
          [this](const sensor_msgs::msg::Image::SharedPtr message) {
            on_raw_image(Camera::kWrist, *message);
          });
      external_raw_subscription_ = create_subscription<sensor_msgs::msg::Image>(
          topic(camera_topic("external", image_transport_)), image_qos,
          [this](const sensor_msgs::msg::Image::SharedPtr message) {
            on_raw_image(Camera::kExternal, *message);
          });
    }

    const auto timing_period_s = get_parameter("timing_log_period_s").as_double();
    if (timing_period_s < 0.0) {
      throw std::invalid_argument("timing_log_period_s must not be negative");
    }
    if (timing_period_s > 0.0) {
      timing_timer_ = create_wall_timer(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::duration<double>(timing_period_s)),
          [this]() { log_timing(); });
    }
    RCLCPP_INFO(get_logger(), "relay ready: namespace=%s transport=%s shm=%s",
                robot_namespace_.c_str(), image_transport_.c_str(), configured_shm_name.c_str());
  }

  ~ObservationRelayNode() override {
    if (!writer_) {
      return;
    }
    try {
      writer_->clear_ready();
      writer_->unlink();
    } catch (const std::exception & error) {
      RCLCPP_WARN(get_logger(), "shared-memory cleanup failed: %s", error.what());
    }
  }

 private:
  template <typename Decode, typename Message>
  void on_image(const Camera camera, const Message & message, Decode decode) {
    const auto received_monotonic_ns = steady_now_ns();
    FlowSpan image_span(flow_trace_, "relay.image_callback", stamp_to_ns(message.header.stamp), received_monotonic_ns);
    try {
      auto image = [&]() {
        FlowSpan decode_span(flow_trace_, "relay.decode", stamp_to_ns(message.header.stamp), received_monotonic_ns);
        return decode(message);
      }();
      const auto source_ros_ns = stamp_to_ns(message.header.stamp);
      ImageFrame frame{
          .rgb = std::move(image),
          .source_ros_ns = source_ros_ns,
          .captured_monotonic_ns = source_to_monotonic_ns(
              source_ros_ns, system_now_ns(), received_monotonic_ns),
          .received_monotonic_ns = received_monotonic_ns,
      };
      std::optional<ObservationSnapshot> snapshot;
      {
        const std::lock_guard<std::mutex> lock(observation_mutex_);
        FlowSpan assemble_span(flow_trace_, "relay.assemble", source_ros_ns, received_monotonic_ns);
        timing_.record_input(received_monotonic_ns);
        if (!assembler_->update_image(camera, std::move(frame))) {
          return;
        }
        const auto source_skew_ns = assembler_->latest_pair_source_skew_ns();
        if (source_skew_ns) {
          timing_.record_pair(*source_skew_ns);
        }
        const auto candidate = assembler_->snapshot(received_monotonic_ns);
        if (candidate) {
          snapshot = std::move(candidate);
        }
      }
      if (snapshot) {
        write_snapshot(*snapshot);
      }
    } catch (const std::exception & error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "rejected RGB observation: %s", error.what());
      clear_ready();
    }
  }

  void on_compressed_image(const Camera camera,
                           const sensor_msgs::msg::CompressedImage & message) {
    on_image(camera, message, [](const auto & input) {
      return decode_compressed_rgb(input);
    });
  }

  void on_raw_image(const Camera camera, const sensor_msgs::msg::Image & message) {
    on_image(camera, message, [](const auto & input) {
      return decode_raw_rgb(input);
    });
  }

  void on_joint_state(const sensor_msgs::msg::JointState & message) {
    const auto joints = extract_arm_joints(message);
    const auto received_ns = steady_now_ns();
    const std::lock_guard<std::mutex> lock(observation_mutex_);
    if (!joints) {
      assembler_->update_joint({}, 0);
      clear_ready_locked();
      return;
    }
    assembler_->update_joint(*joints, received_ns);
  }

  void on_gripper(const std_msgs::msg::Float32 & message) {
    const auto received_ns = steady_now_ns();
    const std::lock_guard<std::mutex> lock(observation_mutex_);
    assembler_->update_gripper(message.data, received_ns);
    if (!std::isfinite(message.data)) {
      clear_ready_locked();
    }
  }

  void write_snapshot(const ObservationSnapshot & snapshot) {
    FlowSpan write_span(flow_trace_, "relay.shm_write", 0, std::max(snapshot.wrist_received_monotonic_ns, snapshot.external_received_monotonic_ns));
    const auto started_ns = steady_now_ns();
    try {
      writer_->write(snapshot);
      const auto elapsed_ns = steady_now_ns() - started_ns;
      const std::lock_guard<std::mutex> lock(observation_mutex_);
      timing_.record_write(elapsed_ns);
    } catch (const std::exception & error) {
      RCLCPP_ERROR(get_logger(), "shared-memory write failed: %s", error.what());
    }
  }

  void clear_ready() {
    try {
      writer_->clear_ready();
    } catch (const std::exception & error) {
      RCLCPP_ERROR(get_logger(), "shared-memory clear failed: %s", error.what());
    }
  }

  void clear_ready_locked() {
    // The writer uses an inter-process flock; do not introduce a second lock
    // order here.  This is only called under observation_mutex_.
    clear_ready();
  }

  void log_timing() {
    RelayTiming report;
    {
      const std::lock_guard<std::mutex> lock(observation_mutex_);
      report = timing_;
      timing_ = RelayTiming{};
    }
    const auto gap_count = report.input_count > 0 ? report.input_count - 1U : 0U;
    const auto mean_gap_ms = gap_count == 0U ? 0.0 :
        static_cast<double>(report.input_gap_sum_ns) / static_cast<double>(gap_count) / 1e6;
    const auto mean_skew_ms = report.pair_count == 0U ? 0.0 :
        static_cast<double>(report.source_skew_sum_ns) /
        static_cast<double>(report.pair_count) / 1e6;
    RCLCPP_INFO(get_logger(),
                "[relay timing] image_input=%llu gap_mean=%.1fms gap_max=%.1fms "
                "pairs=%llu source_skew_mean=%.1fms source_skew_max=%.1fms "
                "writes=%llu write_max=%.1fms",
                static_cast<unsigned long long>(report.input_count), mean_gap_ms,
                static_cast<double>(report.input_gap_max_ns) / 1e6,
                static_cast<unsigned long long>(report.pair_count), mean_skew_ms,
                static_cast<double>(report.source_skew_max_ns) / 1e6,
                static_cast<unsigned long long>(report.write_count),
                static_cast<double>(report.write_max_ns) / 1e6);
  }

  std::string robot_namespace_;
  std::string image_transport_;
  std::unique_ptr<LatestObservationAssembler> assembler_;
  std::unique_ptr<SharedObservationWriter> writer_;
  std::mutex observation_mutex_;
  RelayTiming timing_;
  FlowTrace flow_trace_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr gripper_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr wrist_compressed_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr external_compressed_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr wrist_raw_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr external_raw_subscription_;
  rclcpp::TimerBase::SharedPtr timing_timer_;
};

}  // namespace smolvla_observation_relay

int main(int argc, char * argv[]) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<smolvla_observation_relay::ObservationRelayNode>();
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
  executor.remove_node(node);
  node.reset();
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return 0;
}
