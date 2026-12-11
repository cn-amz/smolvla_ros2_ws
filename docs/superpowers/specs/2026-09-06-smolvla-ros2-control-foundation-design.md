# SmolVLA ROS 2 仿真控制基础设施设计

## 目标

建立一个位于 `CodeSpcae/smolvla_ros2_ws/` 的独立 ROS 2 Jazzy 工作空间。第一阶段让
MuJoCo 水果场景在 `mujoco_ur5_py312` 中以带 viewer 的独立节点运行，并让
`smolvla_ur5e` 中的策略客户端通过 ROS 2 消费双 RGB 与 7D 状态、发布 7D 关节/夹爪动作。

此工作空间为未来 ROS 2 真机适配器和双臂强化学习保留统一边界，但第一阶段只实现单个
UR5e + AG95 + 香蕉/白盒场景。

## 不在范围内

- 不修改或替换 `gello_teleop` 现有真机 RTDE/DH 控制路径。
- 不修改 `smolvla_edge_deploy.edge.runtime`、`inference_worker`、`scheduler` 的推理逻辑。
- 不复用旧 `ros2_ws/mujoco_ros_bridge` 的简化 6-DOF XML、MoveIt 或 FollowJointTrajectory 服务。
- 不在第一阶段实现真实 UR5e ROS 2 驱动、双臂 XML、ROS 2 Control controller-manager 或训练算法。

## 工作空间与包

```text
smolvla_ros2_ws/
├── src/
│   ├── smolvla_mujoco_bridge/    # MuJoCo、viewer、物理、相机与 action 执行
│   ├── smolvla_policy_client/    # ROS topic 到既有 SmolVLA controller 的适配层
│   └── smolvla_interfaces/       # 可选的诊断消息；首版优先使用标准消息
├── launch/
├── config/
└── docs/
```

两个首版包均为 `ament_python` 包。场景默认指向唯一的现有基线
`gello_teleop/scenes/scene_desktop_fruit_pick_place.xml`，并通过 launch 参数覆盖；不复制 XML、AG95
模型或标定资源，避免两个场景定义漂移。

## 节点与所有权

### `smolvla_mujoco_bridge`

- 运行环境：`mujoco_ur5_py312` + ROS 2 Jazzy。
- 独占一个新的 `PickPlaceEnv(control_mode="smolvla_joint")`、其 `model/data`、离屏 renderer 和
  MuJoCo passive viewer。它不导入或调用传统 pick-place controller、GraspNet 入口或真机代码。
- viewer、物理步进、状态提取和图像渲染在节点拥有的仿真线程中执行；ROS executor 只接收动作和处理
  生命周期，不能同时写 MuJoCo data。
- 以 50 Hz 执行最近一条有效 7D action；动作超时或客户端失联时保持最后一次已接受关节目标和夹爪状态。
- 以 30 Hz 发布腕部与外置 RGB，以 50 Hz 发布关节状态；所有消息使用发布时的 ROS clock 时间戳与严格
  单调的 sequence id 诊断。

### `smolvla_policy_client`

- 运行环境：`smolvla_ur5e` + ROS 2 Jazzy + CUDA/ONNX Runtime。
- 不创建 MuJoCo model、viewer 或 renderer；仅订阅仿真观测并发布策略动作。
- 从 `gello_teleop/smolvla_edge_deploy` 导入既有 `AutonomyController`、ONNX worker、RTC 兼容层与
  action scheduler。新增的 ROS observation/backend adapter 是唯一策略侧新代码。
- 将收到的双 RGB 转为既有 `CameraFrame`，将关节状态与夹爪闭合度转为既有 `(7,)` state，并把 scheduler
  选出的动作转换为 ROS trajectory + gripper command。

## ROS 图与消息契约

每个机器人使用 namespace；第一阶段 launch 默认 `robot_namespace:=smolvla_sim`：

| Topic | 类型 | 发布者 → 订阅者 | 语义 |
|---|---|---|---|
| `/<ns>/observation/joint_states` | `sensor_msgs/JointState` | bridge → client | 六个 UR5e 关节实测位置；夹爪闭合度由独立 topic 提供 |
| `/<ns>/observation/gripper_closedness` | `std_msgs/Float32` | bridge → client | 范围 `[0,1]`，0=open、1=closed |
| `/<ns>/camera/wrist/image_raw` | `sensor_msgs/Image` | bridge → client | `rgb8`，640×480，cam1 |
| `/<ns>/camera/external/image_raw` | `sensor_msgs/Image` | bridge → client | `rgb8`，640×480，cam2 |
| `/<ns>/command/joint_trajectory` | `trajectory_msgs/JointTrajectory` | client → bridge | 六个绝对关节目标；首版只使用一条立即生效 point |
| `/<ns>/command/gripper_closedness` | `std_msgs/Float32` | client → bridge | `[0,1]` 的最近指令 |
| `/<ns>/status` | `diagnostic_msgs/DiagnosticArray` | bridge/client → tools | readiness、消息序号、年龄、hold 原因、动作接收结果 |

观测、动作 topic 使用 `KEEP_LAST(1)`、`BEST_EFFORT`；状态与命令都采用 latest-wins，绝不积压历史图像或
chunk。启动/状态诊断使用 `RELIABLE`。客户端以两张图像的本地接收时间和 ROS header 时间差校验配对，超过
100 ms 帧龄或 50 ms 两相机 skew 时不提交 ONNX request。

## 时序与故障处理

1. bridge 启动后重置到 `UR5E_HOME`，打开 viewer，持续发布观察；未收到 action 不报错，只 hold。
2. client 等待新鲜的 7D state 与双 RGB 配对，再启动既有 ONNX worker；模型准备完成前不发布 action。
3. client 的任何异常、Ctrl+C、观测陈旧或推理超时都停止发布；bridge 超过 action watchdog 时 hold，而不
   执行新预测。
4. viewer 关闭使 bridge 停止并发布终止状态；client 检测观测停止后以明确原因退出。
5. bridge 和 client 都写 JSONL 审计。client 复用既有 `autonomy_runs` 格式，bridge 额外记录 action
   sequence、仿真时间和状态序号。

ROS 2 传输带来的接收延迟属于端到端推理延迟的一部分，不能像旧的同步 renderer 一样被隐藏。策略 client
保留既有 300 ms fail-closed 推理窗口；若后续测量显示 ROS 图像传输使其不可达，先优化发布/订阅与
renderer 缓存，再讨论独立的仿真评估阈值，绝不改变真机阈值。

## viewer 与仿真隔离

viewer 永远由 bridge 进程持有；policy client 没有 OpenGL/MuJoCo 依赖。bridge 仅从
`PickPlaceEnv` 创建自己的模型实例，故与用户单独运行的传统规划、GraspNet 或其他训练环境不共享
`MjData`、控制 target 或 viewer。两个实验可以并存，但 GPU 资源竞争应通过不同的 ROS namespace、独立
运行目录和显式 GPU 监控管理。

## 单臂到真机/双臂扩展

- 真机阶段新增 `smolvla_hardware_bridge`，复用本设计的 observation/command topic；内部可以调用当前
  RTDE/DH backend 或未来 ROS 2 driver，不要求改变 policy client。
- 双臂阶段为每臂启动一个 namespace，或由双臂 scene bridge 同时实例化两个 `RobotGroup`。`RobotGroup`
  配置包含 joint names、gripper topic、camera names 和 scene prefix；不在 policy client 中硬编码 UR5e。
- 强化学习环境可直接以同一 observation/action topic 接入，也可在 bridge 内提供向量化 headless 实例；
  viewer 实例始终与训练 worker 隔离。

## 验收标准

1. 两个 conda 环境分别可启动 bridge 与 client，且 bridge viewer 持续显示水果场景。
2. client 成功通过原 ONNX CUDA self-test，并收到新鲜的双 RGB/7D ROS observation。
3. client 发布 action 后，viewer 中 UR5e 与 AG95 变化；停止 client 后 bridge 只 hold。
4. 不启动任何 RTDE、D435i/UVC、DH Modbus 或旧 `ros2_ws` 节点。
5. bridge/client 断连、陈旧图像、错误 action、关闭 viewer 都产生清晰诊断且不崩溃。
6. 所有新接口在 launch 文件、README 与运行记录中可追踪，现有 `gello_teleop` 真机 Runbook 保持有效。
