#include "smolvla_observation_relay/image_codec.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>
#include <string>

namespace smolvla_observation_relay {
namespace {

std::string lowercase(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
    return static_cast<char>(std::tolower(character));
  });
  return value;
}

std::shared_ptr<RgbImage> rgb_image_from_mat(const cv::Mat & rgb) {
  if (rgb.rows != static_cast<int>(kImageHeight) ||
      rgb.cols != static_cast<int>(kImageWidth) || rgb.type() != CV_8UC3) {
    throw std::invalid_argument("decoded image must be 640x480 RGB uint8");
  }
  auto output = std::make_shared<RgbImage>();
  if (rgb.isContinuous()) {
    std::memcpy(output->data(), rgb.data, kImageBytes);
  } else {
    for (int row = 0; row < rgb.rows; ++row) {
      std::memcpy(output->data() + static_cast<std::size_t>(row) * kImageWidth * kImageChannels,
                  rgb.ptr(row), kImageWidth * kImageChannels);
    }
  }
  return output;
}

}  // namespace

std::shared_ptr<RgbImage> decode_compressed_rgb(
    const sensor_msgs::msg::CompressedImage & message) {
  if (lowercase(message.format).find("jpeg") == std::string::npos || message.data.empty()) {
    throw std::invalid_argument("compressed image must use JPEG payload");
  }
  const cv::Mat encoded(1, static_cast<int>(message.data.size()), CV_8UC1,
                        const_cast<std::uint8_t *>(message.data.data()));
  const cv::Mat bgr = cv::imdecode(encoded, cv::IMREAD_COLOR);
  if (bgr.empty()) {
    throw std::invalid_argument("JPEG decode failed");
  }
  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  return rgb_image_from_mat(rgb);
}

std::shared_ptr<RgbImage> decode_raw_rgb(const sensor_msgs::msg::Image & message) {
  if (message.height != kImageHeight || message.width != kImageWidth ||
      message.encoding != "rgb8" || message.step != kImageWidth * kImageChannels ||
      message.data.size() != kImageBytes) {
    throw std::invalid_argument("raw image must be rgb8 640x480 with a packed payload");
  }
  auto output = std::make_shared<RgbImage>();
  std::memcpy(output->data(), message.data.data(), kImageBytes);
  return output;
}

}  // namespace smolvla_observation_relay
