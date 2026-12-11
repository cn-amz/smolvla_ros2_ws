#include "smolvla_observation_relay/image_codec.hpp"

#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <gtest/gtest.h>

namespace smolvla_observation_relay {
namespace {

cv::Mat rgb_test_pattern() {
  cv::Mat image(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  image(cv::Rect(0, 0, 320, 480)).setTo(cv::Scalar(255, 0, 0));
  image(cv::Rect(320, 0, 320, 480)).setTo(cv::Scalar(0, 255, 0));
  return image;
}

TEST(ImageCodec, restoresRgbFromCurrentCompressedImageContract) {
  const cv::Mat rgb = rgb_test_pattern();
  cv::Mat bgr;
  cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
  std::vector<std::uint8_t> encoded;
  ASSERT_TRUE(cv::imencode(".jpg", bgr, encoded, {cv::IMWRITE_JPEG_QUALITY, 95}));

  sensor_msgs::msg::CompressedImage message;
  message.format = "rgb8; jpeg compressed bgr8";
  message.data = encoded;
  const auto decoded = decode_compressed_rgb(message);

  ASSERT_EQ(decoded->size(), kImageBytes);
  EXPECT_GT((*decoded)[0], 240U);
  EXPECT_LT((*decoded)[1], 15U);
  EXPECT_LT((*decoded)[2], 15U);
  const std::size_t green_pixel = (static_cast<std::size_t>(100) * 640U + 500U) * 3U;
  EXPECT_LT((*decoded)[green_pixel], 15U);
  EXPECT_GT((*decoded)[green_pixel + 1U], 240U);
  EXPECT_LT((*decoded)[green_pixel + 2U], 15U);
}

TEST(ImageCodec, rejectsUnexpectedRawImageShapeOrEncoding) {
  sensor_msgs::msg::Image invalid;
  invalid.height = 480;
  invalid.width = 640;
  invalid.encoding = "bgr8";
  invalid.data.resize(kImageBytes);
  EXPECT_THROW(decode_raw_rgb(invalid), std::invalid_argument);
}

}  // namespace
}  // namespace smolvla_observation_relay
