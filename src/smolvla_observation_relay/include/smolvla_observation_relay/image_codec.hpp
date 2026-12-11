#pragma once

#include "smolvla_observation_relay/source_pairer.hpp"

#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <memory>

namespace smolvla_observation_relay {

std::shared_ptr<RgbImage> decode_compressed_rgb(
    const sensor_msgs::msg::CompressedImage & message);
std::shared_ptr<RgbImage> decode_raw_rgb(const sensor_msgs::msg::Image & message);

}  // namespace smolvla_observation_relay
