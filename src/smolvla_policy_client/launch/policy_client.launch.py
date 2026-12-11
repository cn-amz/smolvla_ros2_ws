from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    conda_python = PathJoinSubstitution([
        EnvironmentVariable("CONDA_PREFIX"), "bin", "python",
    ])
    return LaunchDescription([
        DeclareLaunchArgument("robot_namespace", default_value="smolvla_sim"),
        DeclareLaunchArgument("models", default_value=""),
        DeclareLaunchArgument("gello_root", default_value="/home/kaly-guo/CodeSpcae/gello_teleop"),
        SetEnvironmentVariable(
            "SMOLVLA_GELLO_ROOT", LaunchConfiguration("gello_root")),
        DeclareLaunchArgument("control_hz", default_value="50.0"),
        DeclareLaunchArgument("inference_hz", default_value="2.0"),
        DeclareLaunchArgument("execution_points", default_value="25"),
        DeclareLaunchArgument("fixed_diffusion_noise_seed", default_value="0"),
        DeclareLaunchArgument("runtime_provider", default_value="cuda"),
        DeclareLaunchArgument("trt_fp16", default_value="false"),
        DeclareLaunchArgument("trt_engine_cache_dir", default_value=""),
        DeclareLaunchArgument("log_dir", default_value="autonomy_runs"),
        DeclareLaunchArgument("max_runtime_s", default_value="60.0"),
        DeclareLaunchArgument("worker_startup_timeout_s", default_value="180.0"),
        DeclareLaunchArgument("state_max_age_ms", default_value="1000"),
        DeclareLaunchArgument("state_max_skew_ms", default_value="100"),
        DeclareLaunchArgument("image_transport", default_value="jpeg"),
        # MuJoCo is a same-host, 30 Hz asynchronous source.  Its bounded
        # delivery jitter is handled here, while the node default remains the
        # physical-camera 100 ms safety contract.
        DeclareLaunchArgument("image_max_age_ms", default_value="250"),
        DeclareLaunchArgument("image_max_skew_ms", default_value="50"),
        DeclareLaunchArgument("observation_source", default_value="ros"),
        DeclareLaunchArgument("shm_name", default_value=""),
        Node(
            package="smolvla_policy_client",
            executable="smolvla_policy_client",
            name="smolvla_policy_client",
            output="screen",
            # Force the active smolvla_ur5e interpreter rather than the
            # system-Python shebang emitted by system-installed colcon.
            prefix=[conda_python],
            parameters=[{
                "robot_namespace": LaunchConfiguration("robot_namespace"),
                "models": LaunchConfiguration("models"),
                "gello_root": LaunchConfiguration("gello_root"),
                "control_hz": LaunchConfiguration("control_hz"),
                "inference_hz": LaunchConfiguration("inference_hz"),
                "execution_points": LaunchConfiguration("execution_points"),
                "fixed_diffusion_noise_seed": LaunchConfiguration("fixed_diffusion_noise_seed"),
                "runtime_provider": LaunchConfiguration("runtime_provider"),
                "trt_fp16": ParameterValue(
                    LaunchConfiguration("trt_fp16"), value_type=bool),
                "trt_engine_cache_dir": LaunchConfiguration("trt_engine_cache_dir"),
                "log_dir": LaunchConfiguration("log_dir"),
                "max_runtime_s": LaunchConfiguration("max_runtime_s"),
                "worker_startup_timeout_s": ParameterValue(
                    LaunchConfiguration("worker_startup_timeout_s"), value_type=float),
                "state_max_age_ms": LaunchConfiguration("state_max_age_ms"),
                "state_max_skew_ms": LaunchConfiguration("state_max_skew_ms"),
                "image_transport": LaunchConfiguration("image_transport"),
                "image_max_age_ms": ParameterValue(
                    LaunchConfiguration("image_max_age_ms"), value_type=int),
                "image_max_skew_ms": ParameterValue(
                    LaunchConfiguration("image_max_skew_ms"), value_type=int),
                "observation_source": LaunchConfiguration("observation_source"),
                "shm_name": LaunchConfiguration("shm_name"),
            }],
        ),
    ])
