from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("bridge_python", default_value=(
            "/home/kaly-guo/CodeSpcae/smolvla_ros2_ws/.venv-mujoco313/bin/python")),
        DeclareLaunchArgument("robot_namespace", default_value="smolvla_sim"),
        DeclareLaunchArgument("scene_path", default_value=(
            "/home/kaly-guo/CodeSpcae/gello_teleop/scenes/"
            "scene_desktop_fruit_pick_place.xml")),
        DeclareLaunchArgument("gello_root", default_value="/home/kaly-guo/CodeSpcae/gello_teleop"),
        DeclareLaunchArgument(
            "external_camera_calibration",
            default_value=PathJoinSubstitution([
                LaunchConfiguration("gello_root"),
                "calibration",
                "external_20260729",
                "calibration_result.json",
            ]),
        ),
        SetEnvironmentVariable(
            "SMOLVLA_GELLO_ROOT", LaunchConfiguration("gello_root")),
        DeclareLaunchArgument("viewer", default_value="true"),
        DeclareLaunchArgument("seed", default_value="-1"),
        DeclareLaunchArgument("domain_randomization", default_value="false"),
        DeclareLaunchArgument("action_watchdog_ms", default_value="200"),
        DeclareLaunchArgument("timing_log_period_s", default_value="0.0"),
        DeclareLaunchArgument("image_transport", default_value="jpeg"),
        DeclareLaunchArgument("jpeg_quality", default_value="95"),
        DeclareLaunchArgument("banana_model", default_value="ycb_soft"),
        DeclareLaunchArgument("pad_sliding_friction", default_value="0.8"),
        Node(
            package="smolvla_mujoco_bridge",
            executable="smolvla_mujoco_bridge",
            name="smolvla_mujoco_bridge",
            output="screen",
            # Soft scene needs the isolated, rotation-patched MuJoCo runtime.
            prefix=[LaunchConfiguration("bridge_python")],
            parameters=[{
                "robot_namespace": LaunchConfiguration("robot_namespace"),
                "scene_path": LaunchConfiguration("scene_path"),
                "gello_root": LaunchConfiguration("gello_root"),
                "external_camera_calibration": LaunchConfiguration(
                    "external_camera_calibration"
                ),
                "viewer": LaunchConfiguration("viewer"),
                "seed": LaunchConfiguration("seed"),
                "domain_randomization": LaunchConfiguration("domain_randomization"),
                "action_watchdog_ms": LaunchConfiguration("action_watchdog_ms"),
                "timing_log_period_s": ParameterValue(
                    LaunchConfiguration("timing_log_period_s"), value_type=float),
                "image_transport": LaunchConfiguration("image_transport"),
                "banana_model": LaunchConfiguration("banana_model"),
                "pad_sliding_friction": ParameterValue(
                    LaunchConfiguration("pad_sliding_friction"), value_type=float),
                "jpeg_quality": ParameterValue(
                    LaunchConfiguration("jpeg_quality"), value_type=int),
            }],
        ),
    ])
