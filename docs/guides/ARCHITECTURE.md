# 架构与扩展边界

`smolvla_mujoco_bridge` 独占一个新建的 `PickPlaceEnv(control_mode="smolvla_joint")` 实例，并复用
`gello_teleop/scenes/scene_desktop_fruit_pick_place.xml`；它不会共享 MuJoCo `MjData`、控制 target 或 viewer
给感知规划实验。推荐仿真链路为：

```text
MuJoCo bridge (Python, viewer/physics) ──ROS state + RGB──▶
  observation relay (C++, subscriptions/decode/pairing) ──POSIX SHM──▶
    policy client (Python, unchanged worker/RTC/controller) ──ROS actions──▶ bridge
```

relay 从不发布动作、从不创建 MuJoCo、也不导入 `gello_teleop` 推理。它将 640×480 RGB pair、source-derived
monotonic timestamps 和 7D state 在 `flock` 保护下写入一个 latest-only ABI v1 段。policy 的
`observation_source:=shared_memory` 模式不创建相机、关节或夹爪 ROS subscription，也不创建 ROS executor
线程；它只在既有 controller 读取 observation/state 时非阻塞复制最新快照。worker、RTC、scheduler、
`AutonomyController`、300 ms fail-closed 限制和动作 backend 均保持原实现。

仿真默认的 ROS 相机边界是两路 640×480 RGB 的 JPEG topic（`RELIABLE + KEEP_LAST(1)`）；bridge 与 C++ relay
以同一 source timestamp 优先配对，并只允许 50 ms 内的 bounded fallback，之后才提交 shared-memory 观测。
`image_transport:=raw` 仅是兼容性回退，并恢复原始
`sensor_msgs/Image` 与 `BEST_EFFORT`。节点本身保留真实相机的 100 ms 图像年龄默认值，而仿真 launch 单独使用
250 ms 的有界阈值来容纳同机 renderer/DDS 抖动。完整 topic、QoS 与启动参数以
[OPERATION.md](OPERATION.md) 为准，避免将历史设计记录误当成当前运行契约。

未来的 `smolvla_hardware_bridge` 必须消费/发布相同的 observation 和 command topics；内部可选择 RTDE/DH
或 ROS 2 driver，但不能要求修改 policy protocol。双臂时为每条臂启用独立 namespace（例如
`/left_arm/...`、`/right_arm/...`），从而允许强化学习环境和真实硬件桥复用相同消息边界。训练 headless
实例与 viewer 实例应保持分离。
