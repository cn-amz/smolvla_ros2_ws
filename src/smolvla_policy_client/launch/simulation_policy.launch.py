"""Start the C++ observation relay and the unchanged Python SmolVLA controller."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, SetEnvironmentVariable, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    conda_python = PathJoinSubstitution([
        EnvironmentVariable("CONDA_PREFIX"), "bin", "python",
    ])
    relay = Node(
        package="smolvla_observation_relay",
        executable="smolvla_observation_relay",
        name="smolvla_observation_relay",
        output="screen",
        parameters=[{
            "robot_namespace": LaunchConfiguration("robot_namespace"),
            "image_transport": LaunchConfiguration("image_transport"),
            "shm_name": LaunchConfiguration("shm_name"),
            "image_max_skew_ms": ParameterValue(
                LaunchConfiguration("image_max_skew_ms"), value_type=int),
            "state_max_age_ms": ParameterValue(
                LaunchConfiguration("state_max_age_ms"), value_type=int),
            "state_max_skew_ms": ParameterValue(
                LaunchConfiguration("state_max_skew_ms"), value_type=int),
            "timing_log_period_s": ParameterValue(
                LaunchConfiguration("relay_timing_log_period_s"), value_type=float),
        }],
    )
    policy = Node(
        package="smolvla_policy_client",
        executable="smolvla_policy_client",
        name="smolvla_policy_client",
        output="screen",
        # The installed console script has system-Python shebang.  Keep
        # the policy in the active smolvla_ur5e environment instead.
        prefix=[conda_python],
        parameters=[{
            "robot_namespace": LaunchConfiguration("robot_namespace"),
            "models": LaunchConfiguration("models"),
            "gello_root": LaunchConfiguration("gello_root"),
            "image_transport": LaunchConfiguration("image_transport"),
            "observation_source": "shared_memory",
            "shm_name": LaunchConfiguration("shm_name"),
            "image_max_age_ms": ParameterValue(
                LaunchConfiguration("image_max_age_ms"), value_type=int),
            "image_max_skew_ms": ParameterValue(
                LaunchConfiguration("image_max_skew_ms"), value_type=int),
            "state_max_age_ms": ParameterValue(
                LaunchConfiguration("state_max_age_ms"), value_type=int),
            "state_max_skew_ms": ParameterValue(
                LaunchConfiguration("state_max_skew_ms"), value_type=int),
            "control_hz": ParameterValue(
                LaunchConfiguration("control_hz"), value_type=float),
            "inference_hz": ParameterValue(
                LaunchConfiguration("inference_hz"), value_type=float),
            "execution_points": ParameterValue(
                LaunchConfiguration("execution_points"), value_type=int),
            "fixed_diffusion_noise_seed": ParameterValue(
                LaunchConfiguration("fixed_diffusion_noise_seed"), value_type=int),
            "runtime_provider": LaunchConfiguration("runtime_provider"),
            "trt_fp16": ParameterValue(
                LaunchConfiguration("trt_fp16"), value_type=bool),
            "trt_engine_cache_dir": LaunchConfiguration("trt_engine_cache_dir"),
            "log_dir": LaunchConfiguration("log_dir"),
            "max_runtime_s": ParameterValue(
                LaunchConfiguration("max_runtime_s"), value_type=float),
            "worker_startup_timeout_s": ParameterValue(
                LaunchConfiguration("worker_startup_timeout_s"), value_type=float),
        }],
    )
    return LaunchDescription([
        DeclareLaunchArgument("robot_namespace", default_value="smolvla_sim"),
        DeclareLaunchArgument("models", default_value=""),
        DeclareLaunchArgument(
            "gello_root", default_value="/home/kaly-guo/CodeSpcae/gello_teleop"),
        SetEnvironmentVariable(
            "SMOLVLA_GELLO_ROOT", LaunchConfiguration("gello_root")),
        DeclareLaunchArgument("image_transport", default_value="jpeg"),
        # Empty on both processes means the same namespace-derived POSIX name.
        DeclareLaunchArgument("shm_name", default_value=""),
        DeclareLaunchArgument("image_max_age_ms", default_value="250"),
        DeclareLaunchArgument("image_max_skew_ms", default_value="50"),
        DeclareLaunchArgument("state_max_age_ms", default_value="1000"),
        DeclareLaunchArgument("state_max_skew_ms", default_value="100"),
        DeclareLaunchArgument("relay_timing_log_period_s", default_value="0.0"),
        DeclareLaunchArgument("control_hz", default_value="100.0"),
        DeclareLaunchArgument("inference_hz", default_value="2.0"),
        DeclareLaunchArgument("execution_points", default_value="50"),
        DeclareLaunchArgument("fixed_diffusion_noise_seed", default_value="0"),
        DeclareLaunchArgument("runtime_provider", default_value="cuda"),
        DeclareLaunchArgument("trt_fp16", default_value="false"),
        DeclareLaunchArgument("trt_engine_cache_dir", default_value=""),
        DeclareLaunchArgument("log_dir", default_value="autonomy_runs"),
        DeclareLaunchArgument("max_runtime_s", default_value="60.0"),
        # Bounded pre-arm loading window; this does not relax the 300 ms
        # inference fail-closed limit after control is armed.
        DeclareLaunchArgument("worker_startup_timeout_s", default_value="180.0"),
        relay,
        policy,
        RegisterEventHandler(OnProcessExit(
            target_action=policy,
            on_exit=[Shutdown(reason="SmolVLA policy client exited")],
        )),
    ])
