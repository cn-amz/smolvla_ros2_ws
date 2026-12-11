# 操作与诊断

## 环境边界

- `mujoco_ur5_py312`：只运行 `smolvla_mujoco_bridge`，拥有 MuJoCo viewer、物理和 RGB renderer。
- `smolvla_ur5e`：运行 `simulation_policy.launch.py` 的 policy 子进程，使用既有 SmolVLA 推理代码。
- 同一个 simulation-policy launch 中的 `smolvla_observation_relay` 是 C++ ROS 进程；它不加载模型，不依赖
  MuJoCo Conda 包，接收 ROS 观测并写 `/dev/shm`。

> 启动命令必须复制 README 中完整的 fenced `bash` 代码块；文档叙述里的 `...` 仅表示省略，不能作为
> `ros2 launch` 参数输入。不要复制 shell prompt。续行反斜杠 `\` 后不得有空格或其它字符。

两端均需 `source /opt/ros/jazzy/setup.bash`，而且不要在同一终端混用两个 Conda 环境。
Bridge 需要能打开桌面 viewer；无显示器的 smoke test 可加 `viewer:=false` 并使用 `MUJOCO_GL=egl`。
若 `gello_teleop` 不在默认路径，两个 launch 命令都传入同一个
`gello_root:=/absolute/path/to/gello_teleop`；launch 会在子进程导入原推理/场景模块之前设置
`SMOLVLA_GELLO_ROOT`。

bridge 默认从 `<gello_root>/calibration/external_20260729/calibration_result.json` 配置
`external_rgb_camera` 的 eye-to-hand 位姿和 FOV。相机或支架更换后，必须在 bridge launch 覆盖
`external_camera_calibration:=/absolute/path/to/calibration_result.json`；不要以 XML 中的临时固定相机位姿替代
已验证标定。场景的 `banana_left`、`banana_middle`、`banana_right` 三个可视 capsule 也都是碰撞面；
`banana_collision` 仅是非碰撞中心锚点。旧的中央碰撞代理实验不能与当前完整水果碰撞基线混合统计。

## Topic 契约

| Topic | 方向 | 类型 | 频率/策略 |
|---|---|---|---|
| `/smolvla_sim/observation/joint_states` | bridge → client | `sensor_msgs/JointState` | 目标 100 Hz, latest-only |
| `/smolvla_sim/observation/gripper_closedness` | bridge → client | `std_msgs/Float32` | 目标 100 Hz, latest-only |
| `/smolvla_sim/camera/wrist/image_compressed` | bridge → client | `sensor_msgs/CompressedImage`, JPEG q95 of RGB 640×480 | 30 Hz, `RELIABLE + KEEP_LAST(1)`, **default** |
| `/smolvla_sim/camera/external/image_compressed` | bridge → client | `sensor_msgs/CompressedImage`, JPEG q95 of RGB 640×480 | 30 Hz, `RELIABLE + KEEP_LAST(1)`, **default** |
| `/smolvla_sim/command/joint_trajectory` | client → bridge | `trajectory_msgs/JointTrajectory` | one immediate 6-joint point |
| `/smolvla_sim/command/gripper_closedness` | client → bridge | `std_msgs/Float32` | closedness `[0,1]` |
| `/smolvla_sim/status` | bridge → tools | `diagnostic_msgs/DiagnosticArray` | reliable |

状态、动作和 raw 回退使用 `KEEP_LAST(1)+BEST_EFFORT`。紧凑 JPEG 相机对改用
`KEEP_LAST(1)+RELIABLE`，避免一侧相机随机漏帧使完整 RGB pair 长时间缺失；depth 仍为 1，不会向
controller 交付堆积的旧图像。

`simulation_policy.launch.py` 会把 relay 和 policy 固定为同一个 `robot_namespace`、`image_transport` 与
`shm_name`。空 `shm_name` 会在两端同样推导为 `/smolvla_observation_<namespace>`。relay 的 writer 使用
exclusive `flock`，policy reader 使用 nonblocking shared `flock`：读锁忙时只保留上一份私有快照而不阻塞
controller。relay 退出时会清除 ready 并 unlink 段；policy 会重试打开段，不会把其当作进程崩溃。

TensorRT worker 的 `worker_startup_timeout_s` 默认是 180 秒。这只包围从子进程创建到 ONNX self-test
完成的**未 armed**阶段：实测 FP32 cache 命中时仍可能约 70 秒才首次输出 runtime 日志。它不是
`max_sensor_to_result_ns=300 ms` 的替代或放宽；worker ready 后推理 fail-closed 限制保持不变。

`image_transport:=raw` 是兼容回退：两路 topic 相应改为
`/smolvla_sim/camera/{wrist,external}/image_raw`，类型为 `sensor_msgs/Image`、`rgb8` 640×480。bridge 与
policy client 必须使用相同值。JPEG 只改变 ROS payload；policy 在回调中恢复 RGB `uint8[480,640,3]` 后，
进入的仍是原有 SmolVLA 观测与推理链路。用 `ros2 topic hz` 诊断时，也要订阅与所选 transport 对应的 topic。

本机实测 raw 双相机约 55 MB/s，Fast DDS 进 Python 会丢帧而造成 source timestamp 过期；JPEG q95 约
22 KiB/帧，编码/解码约 1.2 ms，像素平均绝对误差约 `0.42/255`。这解决的是 ROS 大 payload delivery
瓶颈。relay 在 C++ 端配对：优先提交同一 source timestamp 的双相机帧；单帧缺失时，只会使用
仍在 50 ms source-skew 门限内的最新组合，绝不拼接超过该门限的两帧。

## 常见状态

共享内存仿真路径增加 `sensor pause` / `sensor resumed`：单次图像过期先保持当前 state，等待 2 秒内的新帧，
然后以新 controller 和空动作队列恢复；旧推理结果按观测时间过滤，worker 保留。持续断流以
`sensor_recovery_timeout` 停止，非法 state 或推理超时仍直接结束。审计分段记录，总时限不重置。

- `ready`：bridge 已 reset，正在发布。
- `action_received`：收到新的有效关节或夹爪指令。
- `action_watchdog_hold`：超过 200 ms 未收到策略动作；保持最后已接受目标。这是安全的正常退化。
- `invalid_joint_trajectory`：不是完整且唯一的六个 UR5e joint name，或包含非法 position。
- `viewer_closed`：用户关闭窗口，bridge 将停止。

需要定位 bridge 帧率时，在 launch 追加 `timing_log_period_s:=1.0`。它每秒打印 `step`、`rgb_pair`、
`image_publish`、`viewer`（启用时）、`tick_work` 和相邻图像的 `image_gap` 的 count/mean/max；默认是
`0`，不影响正常运行日志。

bridge 为同一轮渲染的两张 RGB 图写入同一个 ROS source timestamp。relay 以该 source timestamp 检查
50 ms 相机配对，并换算为本机单调时钟后写入 shared memory；两个 ROS 回调的到达先后不参与相机同步判定。
`smolvla_policy_client` 节点默认仍使用物理相机的 100 ms 图像新鲜度；
`simulation_policy.launch.py` 显式设为
`image_max_age_ms:=250`，用于容纳本机 30 Hz 异步 renderer/DDS 的已测短暂 delivery jitter。它不改变
SmolVLA worker、RTC、scheduler、controller 或 300 ms 推理 fail-closed 限制。真实 ROS 相机接入时必须
显式传入 `image_max_age_ms:=100`（或经过测量后更严格的值），而不是沿用仿真值。

图像或状态持续不新鲜时仍会停止 client；不要提高 watchdog 或修改 300 ms 推理 fail-closed 限制来掩盖问题。

shared-memory RGB stale 的日志会包含 `generation`、`captured_age_ns` 和 `received_age_ns`。前者超限而后者仍
新鲜时，问题在 source timestamp→单调时钟的映射；两者都超限时才表示 relay 或共享内存停止更新。诊断时以
`relay_timing_log_period_s:=1.0` 配合该字段判断，不要先放宽图像 age 门限。

关节与夹爪 state 使用独立 1 s age / 100 ms skew 门限，避免 bridge 同线程 RGB renderer 的短暂阻塞让
原 controller 在发出首条动作前误判 `invalid_state`；它独立于上述 sim-only 图像 age 参数。

策略 client 启动时先从 relay 等待一份有效 7D state，然后等待既有 ONNX worker 完成 warmup/self-test，
再等待该时刻之后由 relay 写入的一对有效 RGB 图像，才进入既有 `AutonomyController`。这避免将 warmup
期间已接近 age 上限的首帧送入保持
300 ms fail-closed 限制的推理链路；不改变 worker、RTC、scheduler 或 controller 的推理逻辑。

## TensorRT 对比

`runtime_provider` 默认是 `cuda`。当 `gello_teleop` 已包含 TRT-EP 接入且先通过其
`SMOLVLA_AUTONOMY_RUNBOOK.md` 的离线 self-test 后，策略 client 可以复用同一模型的 ORT cache：

```bash
# 必须选定一个实际 ONNX 模型目录；以下为 foveated 30k 示例。
export SMOLVLA_MODELS=/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_pick_banana_gripper_foveated_task_smolvla_50ep_030000steps_7d_rtc_20260819/onnx

# 先用 FP32 建立并验证独立 cache；保持 bridge 启动方式不变。
ros2 launch smolvla_policy_client simulation_policy.launch.py \
  models:="$SMOLVLA_MODELS" image_transport:=jpeg \
  runtime_provider:=trt trt_fp16:=false \
  trt_engine_cache_dir:="$SMOLVLA_MODELS/engines/ort_trt_fp32"

# 仅当 FP32 参考 self-test 通过后，再比较 FP16。
ros2 launch smolvla_policy_client simulation_policy.launch.py \
  models:="$SMOLVLA_MODELS" image_transport:=jpeg \
  runtime_provider:=trt trt_fp16:=true \
  trt_engine_cache_dir:="$SMOLVLA_MODELS/engines/ort_trt_fp16"
```

两个 cache 路径故意按精度分开，避免 FP16 与 FP32 engine 混用。首次启动包含 TensorRT engine 构建，不能用作
延迟比较；在 worker 输出含 `TensorrtExecutionProvider` 且 self-test 通过后，重启一次再记录稳定延迟。
如果 provider 未选中或 self-test 失败，停止 policy client，bridge 会安全进入 `action_watchdog_hold`。

## 清理顺序

1. Ctrl+C 停止 policy client，确认 bridge 进入 `action_watchdog_hold`。
2. 关闭 MuJoCo viewer 或 Ctrl+C 停止 bridge。
3. 如需下一次运行，重新 source 各自环境和 `install/setup.bash`。

bridge 的 `run()` 无论正常结束、关闭 viewer 或收到 Ctrl+C，都会先关闭 bridge 所有的 MuJoCo renderer/viewer
资源，再销毁 ROS node；若仍出现 native crash，应保留 bridge 终端的完整退出日志用于定位。
