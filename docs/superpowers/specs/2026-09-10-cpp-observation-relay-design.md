# C++ Observation Relay Design

## Goal

将 ROS 2 观测接收、JPEG 解码、双相机配对与 SmolVLA Python controller 完全分离为两个进程，消除 Python
ROS callback 和 50 Hz controller 的 GIL/调度竞争，同时不修改 `gello_teleop` 中既有的 ONNX worker、RTC、
scheduler、`AutonomyController` 或其 300 ms fail-closed 规则。

## Scope and non-goals

- 新增一个通用 C++ ROS 2 包 `smolvla_observation_relay`。
- relay 消费一个机器人 namespace 下的关节、夹爪和两路 RGB topic，并向同机 Python policy 暴露最新完整观测。
- 初版支持当前 JPEG q95 topic；`raw` 保留为兼容回退，也由 relay 接收而不是交给 Python。
- 既有 `smolvla_mujoco_bridge`、模型文件、TensorRT cache、action topic 和 controller 策略保持不变。
- 不在本变更中实现真实 RTDE、双臂 task、训练环境或新的模型控制算法；未来硬件/双臂只复用 relay 的 namespace
  和 topic 契约。

## Process topology

```text
MuJoCo / future hardware bridge
  ├─ joint_states + gripper ─┐
  └─ two RGB topics ─────────┼─> smolvla_observation_relay (C++, rclcpp)
                             │       JPEG/raw decode, source-stamp pairing,
                             │       state validation, shared-memory writer
                             │
                             └─> /dev/shm/smolvla_observation_<namespace>
                                           │
                                           ▼
                              smolvla_policy_client (Python, controller main thread)
                              existing worker / RTC / scheduler / controller
                                           │
                                           ▼
                               existing ROS action publishers → bridge
```

Terminal A 仍只运行 `smolvla_mujoco_bridge` 和 viewer。Terminal B 的新 simulation launch 同时启动 C++ relay
与 Python policy，因此用户仍只需要两个终端；实际运行时共有三个进程。

## C++ relay

`smolvla_observation_relay` 是一个 `ament_cmake` / C++17 包，依赖 `rclcpp`、`sensor_msgs`、`std_msgs`、
`cv_bridge` 和 OpenCV。它提供 `smolvla_observation_relay` executable，并接受下列参数：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `robot_namespace` | `smolvla_sim` | 输入 topic 与共享内存名称的 namespace |
| `image_transport` | `jpeg` | `jpeg` 或 `raw`；两端必须一致 |
| `image_max_skew_ms` | `50` | source timestamp 配对的最大偏差 |
| `state_max_age_ms` | `1000` | joint/gripper 接收时间最大年龄 |
| `state_max_skew_ms` | `100` | joint/gripper 接收时间最大偏差 |
| `shm_name` | 自动从 namespace 导出 | POSIX shared-memory 名称；双臂时必须显式唯一 |

JPEG topic 使用 `RELIABLE + KEEP_LAST(1)`；raw 回退使用 `BEST_EFFORT + KEEP_LAST(1)`，与 MuJoCo bridge
保持一致。relay 在 C++ callback 中将 JPEG 解成 RGB `uint8[480,640,3]`；只保留每个相机最近三张 source
frame，优先 exact source timestamp，只有在 source 差不超过 50 ms 时才使用回退组合。它绝不会把超过
`image_max_skew_ms` 的图像写入共享内存。

关节和夹爪同样只保留最新值。relay 每次获得完整 pair 或更新有效状态时写入最新完整 observation；不累计队列。
若 image/state 不完整或不合法，header 的 `READY` flag 清除。它仍保留最后一份 payload 以避免无意义内存
清零，但 policy 必须把 `READY`/年龄检查当成唯一有效性依据。

## Shared-memory ABI

relay 使用 `shm_open` 创建 `/smolvla_observation_<sanitized-namespace>`，对应 Linux
`/dev/shm/smolvla_observation_<sanitized-namespace>`。ABI 固定为 v1：64-byte 对齐 header 后依次存放 wrist
RGB 和 external RGB，每张固定为 640 × 480 × 3 `uint8`。header 包含：

- magic、ABI version、header bytes、总 bytes、width/height/channels；
- `READY` flag 与递增 `generation`；
- wrist/external 的 source-derived monotonic capture time 和 local receive time；
- joint 与 gripper receive time、7D float32 state、state validity flag；
- writer PID，方便诊断失效 owner。

relay 和 Python reader 均通过同一个 POSIX file descriptor 使用 `flock`：C++ 写入持有 `LOCK_EX`，Python 刷新
持有 `LOCK_SH | LOCK_NB`。reader 只在新 generation 时，将完整 header 和两张图复制到本地 latest cache 后再释放锁；
因此 inference worker 的共享内存 copy 永远不会读到 C++ 正在覆盖的画面。锁不可用时 reader 保留本地上一帧，
最终由时间年龄检查 fail-closed，而不是阻塞 controller。relay 正常退出时清除 `READY` 并 `shm_unlink`；异常退出
留下的 segment 也会因 header 时间过期而被 policy 拒绝。

Python reader 不会使用 rclpy subscription、executor 或 callback thread。它在 controller 主线程的
`current_state()` / `frames.snapshot()` 处非阻塞刷新 mmap cache：图像年龄默认继续由 policy node 的保守
100 ms 参数定义，仿真 launch 暂保留已验证的 250 ms override，直到 relay 60 秒 soak 记录证明可进一步收紧。

## Python policy changes

`smolvla_policy_client` 增加 `observation_source` 参数：

- `shared_memory`：新默认 simulation 路径。创建 `SharedMemoryObservationCache`，不创建 image/state ROS
  subscriptions，也不启动 executor thread；既有 action publishers 和 `AutonomyController` 保持原用法。
- `ros`：保留当前 direct ROS adapter 作为诊断/兼容路径，不作为 README 推荐启动方式。

`SharedMemoryObservationCache` 公开与当前 `RosObservationCache` 相同的 `snapshot(state, now_ns)` 和
`latest_pair_ns()` 接口，并提供 `current_state(now_ns)`。因此 `SmolVLAPolicyNode.build_controller()`、worker、
RTC 与 action backend 不需要理解进程隔离。若 shared-memory segment 未出现、ABI 不匹配、`READY` 清除、状态过期、
图像过期或相机 source-skew 超限，cache 返回相同的 `SensorNotReady` / invalid state，继承既有 controller 的
fail-closed 行为。

## Launch and operations

保留 `mujoco_bridge.launch.py` 作为 Terminal A。新增 `simulation_policy.launch.py`：同一 namespace、transport、
时间门限和 shared-memory name 同时传给 relay 与 policy client；通过启动顺序/预检确保 policy 在 relay 创建
segment 后才进入 worker warmup。原 `policy_client.launch.py` 保留，默认 `observation_source:=ros`，用于单元
调试与 legacy direct ROS 比较。

README 的推荐 TensorRT FP32、FP16 和 CUDA 命令切换到 `simulation_policy.launch.py`。增加以下诊断：

- `ros2 node list` 中同时有 relay 与 policy；
- `/dev/shm/smolvla_observation_smolvla_sim` 存在；
- relay 日志报告输入 pair rate、source skew、共享内存 write gap；
- 60 秒 TRT FP32 soak 必须以 `runtime_timeout` 结束且审计含连续 dispatch，不能以 `sensor_not_ready` 或
  `inference_timeout` 结束。

操作文档明确：raw 与 JPEG 的选择必须同时传给 bridge 与 simulation-policy launch；不要运行 direct ROS policy
和 shared-memory policy 两个 client；真实硬件每条臂使用独立 ROS namespace 和独立 `shm_name`。

## Test strategy and acceptance criteria

1. C++ unit tests覆盖 shared-memory layout bytes、`flock` writer/reader 可见性、JPEG BGR→RGB 恢复、exact source
   pair、50 ms fallback pair、过大 source skew 拒绝、state 年龄/偏差拒绝及 namespace→shared-memory name 映射。
2. Python unit tests 覆盖 ABI v1 reader、未 ready segment、陈旧/不配对 observation、state reader 以及 policy 的
   `shared_memory` 模式不创建观测 subscriptions/executor。
3. 保留并运行现有 bridge 与 direct ROS adapter 测试，确保 raw/JPEG 契约没有回归。
4. `colcon build --packages-select smolvla_observation_relay smolvla_mujoco_bridge smolvla_policy_client` 成功。
5. 在独立 `ROS_DOMAIN_ID` 中启动 headless bridge 和 simulation-policy TensorRT FP32，运行 60 秒；relay 30 Hz、
   worker self-test 通过，审计必须记录 dispatch，并以预期 `runtime_timeout` 结束。随后以 `viewer:=true` 复跑短时
   10 秒验证 viewer 不破坏通信。

## Safety boundaries

- 不提高或删除原有 300 ms inference fail-closed 限制。
- 不让 relay 发布任何动作，也不接触 RTDE/真实硬件。
- Python policy 只在完整、有效、未过期 observation 下调用既有 controller；异常或 relay 停止一律使 bridge 的
  action watchdog hold。
- 不共享 MuJoCo model/data/viewer；它们继续由 `smolvla_mujoco_bridge` 独占。
