cmake_minimum_required(VERSION 3.16)
project(smolvla_observation_relay)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_gtest REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)

add_library(smolvla_observation_shm
  src/observation_shm.cpp
  src/observation_assembler.cpp
  src/relay_contract.cpp
  src/source_pairer.cpp
  src/image_codec.cpp)
target_compile_features(smolvla_observation_shm PUBLIC cxx_std_17)
target_include_directories(smolvla_observation_shm PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(smolvla_observation_shm
  rclcpp sensor_msgs std_msgs cv_bridge)
target_link_libraries(smolvla_observation_shm ${OpenCV_LIBS})

add_executable(smolvla_observation_relay src/relay_node.cpp)
target_compile_features(smolvla_observation_relay PRIVATE cxx_std_17)
target_link_libraries(smolvla_observation_relay smolvla_observation_shm)
ament_target_dependencies(smolvla_observation_relay
  rclcpp sensor_msgs std_msgs)

install(TARGETS smolvla_observation_shm
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(TARGETS smolvla_observation_relay
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  ament_add_gtest(test_observation_shm test/test_observation_shm.cpp)
  target_link_libraries(test_observation_shm smolvla_observation_shm)
  ament_add_gtest(test_source_pairer test/test_source_pairer.cpp)
  target_link_libraries(test_source_pairer smolvla_observation_shm)
  ament_add_gtest(test_observation_assembler test/test_observation_assembler.cpp)
  target_link_libraries(test_observation_assembler smolvla_observation_shm)
  ament_add_gtest(test_relay_contract test/test_relay_contract.cpp)
  target_link_libraries(test_relay_contract smolvla_observation_shm)
  ament_add_gtest(test_image_codec test/test_image_codec.cpp)
  target_link_libraries(test_image_codec smolvla_observation_shm ${OpenCV_LIBS})
  ament_target_dependencies(test_image_codec sensor_msgs)
endif()

ament_export_include_directories(include)
ament_export_libraries(smolvla_observation_shm)
ament_package()
