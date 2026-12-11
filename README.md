# SmolVLA ROS 2 仿真控制工作空间

文档放在 [docs/](docs/README.md)，训练日志和实验产物放在 [experiments/](experiments/README.md)；[目录存放规则](docs/DOCUMENTATION_LAYOUT.md)。

**问题排查与修复入口：[问题解决索引](问题解决索引.md)**（输入、超时、物理保护、GPU 故障及实验中断）

文档分类入口：[项目文档导航](docs/README.md) · [工程修复与风险](docs/engineering/README.md) · [强化学习实验](docs/reinforcement-learning/README.md)

> 2026-09-26 链路优化：已加入可复现的多种子训练/独立验证、配对评测置信区间，修复物理帧跳参数与动作部分发布问题。参考体积缓存使本机局部物理步耗时下降约23.4%；仍未达到100Hz完整链路验收。已有PPO仅证明固定条件改善，尚无泛化增益结论。见 [三方向分析与验证](docs/reinforcement-learning/reports/rl-optimization-20260926/REPORT.md) 和 [下一阶段强化学习方案](docs/reinforcement-learning/reports/rl-optimization-20260926/RL_DESIGN.md)。下方日期较早的状态为历史记录。


> 2026-09-18 更新：已加入安装接触过滤与指垫大压缩恢复压力，真实翻转快照及13,500子步整机序列回归通过；在线TRT仍出现推理超时，抓取成功率尚未验收。以 [本次修复报告](docs/SOFTBODY_COMPRESSION_FIX_20260918.md) 为准，下方保留历史排查记录。


> 最新排查：接近抓取时右指垫强压缩翻转已复现，物理问题尚未解决；当前软体默认模式仍是实验状态。已优化重复求解并加入失败快照，见 [翻转排查报告](docs/SOFTBODY_APPROACH_INVERSION_20260917.md)。


**默认 ROS bridge 已切换为 `ycb_soft`：软香蕉 + 两块软指垫。**
使用工作空间内持久的 `.venv-mujoco313`（含旋转修复），原 `mujoco_ur5_py312` 保持不变。
[接入结果、运行限制和复现](docs/SOFTBODY_ROS_INTEGRATION_20260917.md)。
离线夹具已通过抬升/保持/释放；完整 ROS 场景已通过运动、实际夹爪反馈和双相机检查，
**尚未验证策略抓取成功率**。本轮完整 ROS 烟测约 27 Hz 状态 / 11 Hz 双相机，未达到目标 100 / 30 Hz。
重启终端 A、B 后生效；旧命令若显式带 `banana_model:=ycb`，仍会选择刚体，请改成 `ycb_soft`。
新窗口接手见 [交接文档](docs/HANDOFF_SOFTBODY_GRASP_20260917.md)。

这个工作空间将 MuJoCo 水果场景与 SmolVLA 推理拆为三个 ROS 2 进程：bridge 是唯一创建
MuJoCo model/data/viewer 的进程；C++ relay 独占 ROS 观测接收、JPEG 解码、双相机配对并写入 latest-only
POSIX shared memory；策略客户端只复用 `gello_teleop` 中现有的 ONNX worker、RTC 兼容层、scheduler 和
`AutonomyController`。它不会启动 RTDE、D435i/UVC、DH Modbus、MoveIt 或旧 `ros2_ws`。**推理、chunk
scheduler 与控制器的原始实现均未改动**；ROS 适配层单独配置模型时间轴和控制采样周期。

## 100 Hz 插值控制（2026-09-15）

`simulation_policy.launch.py` 现在默认 `control_hz:=100.0 execution_points:=50 inference_hz:=2.0`。
模型动作间隔仍读取 `deploy_config.json` 的 `fps`（当前模型 50 Hz），关节目标每 10 ms
在线性插值轨迹上取一次值。150 ms 延迟对应跳到模型第 7.5 点，不是第 15 点；动作不会加速。
夹爪保持原调度器的离散取值方式，RTC 推理及其 chunk 衔接逻辑不变。

桥接端每步推进 10 ms 仿真时间，图像仍为目标 30 Hz；错过的图像发布时隙不补发。
升级后需重启下文的终端 A（bridge）和终端 B（policy），启动命令不变。
这是目标控制频率，并非硬实时保证；请用 timing 日志和 topic hz 验证推理、viewer 同开时的实际频率。
100 Hz 插值不等于解决所有跨 chunk 回退或传感器暂停问题。

对比原 50 Hz 下发时，在终端 B 的完整 launch 命令末尾追加
`control_hz:=50.0 execution_points:=25 inference_hz:=2.0`。
直接使用旧 `policy_client.launch.py` 的默认值仍为 50 Hz / 25 点。

原有真实机器人运行流程仍以
[SMOLVLA_AUTONOMY_RUNBOOK.md](../gello_teleop/docs/SMOLVLA_AUTONOMY_RUNBOOK.md) 为准；此前直接进程内
MuJoCo 尝试的历史记录在
[SMOLVLA_SIMULATION_RUNBOOK.md](../gello_teleop/docs/SMOLVLA_SIMULATION_RUNBOOK.md)。后者保留为旧的进程内
MuJoCo 路径与历史记录；要使用 viewer 和 ROS 2 隔离链路时，以本 README 为唯一启动入口。

## 构建

夹爪修正（2026-09-16）：刚体模式使用独立的 `FeedbackPickPlaceEnv`；软体模式使用 `SoftBodyEnvironment`，两者均恢复香蕉与 AG95
夹指/连杆/底座的碰撞。开合通过执行器和物理接触求解，不再在动作步进中强制覆盖 qpos/qvel，
也不再使用单侧/双侧软件锁定或虚拟香蕉吸附。`gripper_closedness` 反馈来自实际关节位置归一化
（关节坐标 / 0.93），不再回报目标命令；它不是毫米开口宽度的标定值。
模型、真机和共享规划环境实现不变。更新后重启 bridge 和 policy；启动命令不变。
这项修复不保证抓取成功，也没有移除碰撞或强制夹爪穿过物体。

仿真执行器启用原有位置/速度偏置反馈，力矩限幅为 ±2 Nm（仿真调试值，非真机标定）。
保留五组关节联动 equality，禁用与其冲突的两组 pin-connect 约束；这是单自由度近似，
不是已验证的完整 AG95 动力学模型。接触时间常数为 4 ms。
此前低摩擦 capsule 版本的八段动作离线重放、每 10 ms 检查接触：最大检测穿透约 2.47 mm（调整前约 8.94 mm）。
这不是全部物理子步的上界，也不代表实机或在线抓取成功；需继续在 viewer 中验证。

```bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312
source /opt/ros/jazzy/setup.bash
colcon build --packages-select \
  smolvla_mujoco_bridge smolvla_observation_relay smolvla_policy_client
```

JPEG transport 依赖两个 Conda 环境都能导入 OpenCV；构建前可快速确认：

```bash
python -c 'import cv2; print(cv2.__version__)'
```

## 按模式启动

### 香蕉模型与摩擦对比（2026-09-16）

指垫滑动摩擦默认已从 `0.001` 修正为 `0.8`，每次 reset 后保持；夹持力矩不变。
`0.8` 是待标定的仿真初值，不是橡胶/香蕉的实测值。原先指垫 `priority=2` 覆盖香蕉摩擦，
因此只提高香蕉摩擦不会解决问题。当前默认已是 `ycb_soft`，下列 `ycb` / `capsule` 仅供刚体对照。

仅需刚体 YCB 对照时：停止旧终端 A、B，终端 A 完整执行（软体使用下方“终端 A”命令）：

```bash
source /home/kaly-guo/anaconda3/bin/activate mujoco_ur5_py312
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source install/setup.bash
ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py \
  viewer:=true image_transport:=jpeg timing_log_period_s:=1.0 \
  banana_model:=ycb pad_sliding_friction:=0.8 \
  bridge_python:=/home/kaly-guo/anaconda3/envs/mujoco_ur5_py312/bin/python
```

随后按下文原来的终端 B 命令启动推理；模型权重、相机话题和推理参数均不变。
做旧几何对照时，同样完整执行上面的代码块，只将 `banana_model:=ycb` 改为 `banana_model:=capsule`。
复现旧低摩擦时再将 `pad_sliding_friction:=0.8` 改为 `pad_sliding_friction:=0.001`。
每次切换均重启 A、B，避免沿用旧场景的 RTC 动作队列。

YCB 使用官方 16k 纹理扫描网格和四块 CoACD 凸碰撞体，尺寸约 197 × 73 × 37 mm，
不是单个填平弯曲处的凸包。质量保留 0.12 kg 作对照，尚未按实物称重标定；它仍是刚体。
来源、CC BY 4.0 署名、生成方法及测试限制见 [香蕉与接触说明](docs/BANANA_CONTACTS.md)。

每次实验都使用相同的**终端 A**；只启动一个**终端 B**，在 CUDA、TRT FP32、TRT FP16 三种
策略模式中任选一种。终端 B 的一个 launch 同时启动 C++ relay 与 policy client。不要同时启动多个
simulation-policy launch，否则它们会同时向同一仿真机械臂发布指令。

> **复制规则**：以下每个 fenced `bash` 代码块都是一条可直接执行的完整命令序列。不要复制 shell
> prompt（如 `(smolvla_ur5e) ...$`），也不要把说明文字中的 `...` 输入到终端；`...` 不是 ROS 2
> launch 参数。多行 launch 命令的每个 `\` 必须是该行最后一个字符，或将整个 `ros2 launch ...`
> 命令改为单行执行。

### 终端 A：MuJoCo bridge + viewer（所有模式共用）

2026-09-15 场景对齐：ROS bridge 加载标定后，在独立 MuJoCo model 上应用 `real_scene.py` 配置。
参照原始演示 `session_20260730_192712` 的手外图像，将白盒改成平铺 A4 白纸，估算纸张与香蕉的桌面位置，
调整香蕉为水平弯曲形状及一致碰撞面，减弱阴影并设置腕部实测 FOV。共享 planning XML 不受该配置修改。
位置来自人工图像点与标定射线的桌面交点，属于近似；软体香蕉已有纹理，尚未加入镜头畸变及杂物，也未验证策略抓取成功率。
原环境的白盒奖励/成功判定不随此配置重标定，不可用于该场景的任务成功率统计。
修改后需重启终端 A；终端 B 的模型和推理命令不变。

该进程独占 MuJoCo model/data/viewer，并以目标 100 Hz 步进并发布状态、约 30 Hz 发布两路 RGB；它不加载
SmolVLA，不连接真实硬件。默认 `image_transport:=jpeg`（quality 95）：它将单帧从约 900 KiB raw 缩到
约 22 KiB，从而避免 Fast DDS/Python 对两路 raw 图像的大量丢帧；发送端与接收端都保留 RGB 640×480
观测契约和同一 source timestamp。JPEG camera topic 使用 `RELIABLE + KEEP_LAST(1)`；状态/动作仍是
latest-only，因而可靠传输不会积压一串旧图像。

外置相机默认加载
`gello_teleop/calibration/external_20260729/calibration_result.json`：该文件的 eye-to-hand 外参与内参会同时
设置 MuJoCo 的 `external_rgb_camera` 位姿和 FOV。默认路径随 `gello_root` 派生；相机或支架改变后，必须传入
同一安装关系下的新标定文件，例如
`external_camera_calibration:=/absolute/path/calibration_result.json`，不能继续把仿真画面当作与真机对齐的观测。

当前默认香蕉和两个指垫都是体积软体，没有吸附或强制跟随香蕉的逻辑。每个策略步推进 10 个 1 ms
物理子步；100 Hz 是目标，不代表墙钟实时速度。启动日志必须显示 `scene=ycb_soft nflex=3`。

```bash
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source install/setup.bash
ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py \
  viewer:=true image_transport:=jpeg jpeg_quality:=95 \
  banana_model:=ycb_soft timing_log_period_s:=1.0
```

launch 会显式使用 `.venv-mujoco313/bin/python`，不依赖当前激活的 Conda 环境。
本机已构建该运行时；迁移或重建时执行 `bash scripts/setup_softbody_runtime.sh`。

若 `gello_root` 不在默认路径，launch 会相应查找其 `calibration/external_20260729/calibration_result.json`。使用不同
标定时只覆盖该参数，不需要修改场景 XML：

```bash
ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py \
  viewer:=true image_transport:=jpeg \
  external_camera_calibration:=/absolute/path/to/calibration_result.json
```

### 选择本次实验的模型（终端 B 必做）

`models` 不再有默认 checkpoint，必须传入一个实际存在的 ONNX 目录。以下是你提到的 foveated
30k checkpoint 示例；若要比较 uniform、旧 15k 或其它模型，只替换这一行。每个模型会在自己的
`$SMOLVLA_MODELS/engines/` 下生成独立的 TensorRT cache。

```bash
export SMOLVLA_MODELS=/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_pick_banana_gripper_foveated_task_smolvla_50ep_030000steps_7d_rtc_20260819/onnx
test -f "$SMOLVLA_MODELS/g1_prefix.onnx" -a -f "$SMOLVLA_MODELS/g2_denoise.onnx"
```

### 终端 B：CUDA 基线（relay + policy）

这是默认、无需 TensorRT 安装的对照组。当前机器上策略推理接近 300 ms fail-closed 时限；若仍出现
`inference_timeout`，它可用于检查 ROS/MuJoCo 链路，但不应作为稳定闭环性能结论。

```bash
source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source install/setup.bash
export SMOLVLA_GPU_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$SMOLVLA_GPU_LIBS/cu13/lib:$SMOLVLA_GPU_LIBS/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SMOLVLA_MODELS=/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_pick_banana_gripper_foveated_task_smolvla_50ep_030000steps_7d_rtc_20260819/onnx
ros2 launch smolvla_policy_client simulation_policy.launch.py \
  models:="$SMOLVLA_MODELS" image_transport:=jpeg
```

### 终端 B：TensorRT FP32（先做；relay + policy）

本机已安装 TensorRT CUDA 13 `10.13.3.9`，**不要重复执行 curl 或 pip 安装命令**。先在终端 B
确认版本；输出 `10.13.3.9` 后直接运行本节的 FP32 client。

```bash
source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e
python -c 'import tensorrt as trt; print(trt.__version__)'
```

若这条版本检查失败，停止启动并依照原仓库
[SMOLVLA_AUTONOMY_RUNBOOK.md](../gello_teleop/docs/SMOLVLA_AUTONOMY_RUNBOOK.md#tensorrt-对比先-fp32后-fp16)
在**另一台新机器**完成安装；不要将网页 Markdown 链接直接粘贴进 shell。首次 FP32 engine 已经在
foveated 模型目录生成；重新启动时只会命中 cache，不需要再次下载或构建。

本机即使命中 FP32 engine cache，两个约 1.6 GiB ONNX/TensorRT session 的首次子进程初始化实测仍可能约
70 秒，且 runtime 日志会在 session 创建后才出现。因此 simulation policy 的**预启动**门限为 180 秒；这不
会放宽模型 ready 后既有的 300 ms 推理 fail-closed 限制。启动后请等待 `self_test PASS`，不要在 60 秒时
手动中断。需要更严格或更长的预启动窗口时，只在 launch 末尾追加例如 `worker_startup_timeout_s:=240.0`。

```bash
source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source install/setup.bash
export SMOLVLA_GPU_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
export SMOLVLA_TRT_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/tensorrt_libs"
export LD_LIBRARY_PATH="$SMOLVLA_GPU_LIBS/cu13/lib:$SMOLVLA_GPU_LIBS/cudnn/lib:$SMOLVLA_TRT_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SMOLVLA_MODELS=/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_pick_banana_gripper_foveated_task_smolvla_50ep_030000steps_7d_rtc_20260819/onnx
ros2 launch smolvla_policy_client simulation_policy.launch.py \
  models:="$SMOLVLA_MODELS" image_transport:=jpeg \
  runtime_provider:=trt trt_fp16:=false \
  trt_engine_cache_dir:="$SMOLVLA_MODELS/engines/ort_trt_fp32"
```

上面的最后四行就是完整启动命令；**不要**在命令末尾加 `...`。若只想确认 launch 接受哪些参数，可单独运行：

```bash
ros2 launch smolvla_policy_client simulation_policy.launch.py --show-args
```

### 终端 B：TensorRT FP16（仅在 FP32 通过后；relay + policy）

FP16 使用独立 cache，不会覆盖 FP32。启动前必须已在 FP32 模式看到
`TensorrtExecutionProvider` 与 `self_test PASS`；随后比较 warmup 后的稳定 chunk 延迟和任务行为。

```bash
source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e
source /opt/ros/jazzy/setup.bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
source install/setup.bash
export SMOLVLA_GPU_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
export SMOLVLA_TRT_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/tensorrt_libs"
export LD_LIBRARY_PATH="$SMOLVLA_GPU_LIBS/cu13/lib:$SMOLVLA_GPU_LIBS/cudnn/lib:$SMOLVLA_TRT_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SMOLVLA_MODELS=/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_pick_banana_gripper_foveated_task_smolvla_50ep_030000steps_7d_rtc_20260819/onnx
ros2 launch smolvla_policy_client simulation_policy.launch.py \
  models:="$SMOLVLA_MODELS" image_transport:=jpeg \
  runtime_provider:=trt trt_fp16:=true \
  trt_engine_cache_dir:="$SMOLVLA_MODELS/engines/ort_trt_fp16"
```

两个终端必须在同一 ROS domain。若策略 client 的 ONNX self-test 成功但 bridge 仍 hold，检查相机与状态
topic 是否新鲜；不要把 CUDA/TensorRT 动态库设置放进已启动的 Python 进程内。

三种模式均通过同一个 `start_inference_worker()`，只改变 execution provider、精度和 cache；MuJoCo
bridge、C++ relay 的观测契约、SmolVLA action 生成、RTC 与控制器逻辑保持一致。`policy_client.launch.py`
仍保留 `observation_source:=ros` 的直连兼容路径，供未来真实 ROS 相机 adapter 单独调试；它不是当前仿真
推荐启动方式。

## 验证

共享内存仿真路径遇到 `sensor_not_ready` 时，会保持当前关节位置和夹爪闭合度，等待停顿之后采集的新 RGB。
恢复窗口为 2 秒；恢复后重建 controller/action queue，过滤停顿之前的推理结果，继续复用已加载的 TRT worker。
日志为 `sensor pause` / `sensor resumed`；持续断流以 `sensor_recovery_timeout` 结束。250ms 图像门限、
300ms 推理门限保持不变，`inference_timeout` 不自动重试。每次恢复对应一个新的审计 run，总运行时长不会重置。
此功能处理短暂断流，尚不代表底层 viewer/渲染停顿已消除。更新后重新构建 `smolvla_policy_client` 并重启终端 B。

在已 source bridge 环境的第三个终端执行：

```bash
ros2 node list
ros2 topic hz /smolvla_sim/observation/joint_states
ros2 topic hz /smolvla_sim/camera/wrist/image_compressed
ros2 topic info /smolvla_sim/camera/wrist/image_compressed --verbose
ros2 topic echo /smolvla_sim/status --once
ls -l /dev/shm/smolvla_observation_smolvla_sim
```

预期关节状态目标 100 Hz、腕部图像约 30 Hz，且 JPEG topic 的 `Reliability` 为 `RELIABLE`。relay 会创建
`/dev/shm/smolvla_observation_smolvla_sim`（自定义 namespace 时名称随之安全转写）；只有完整 RGB pair 和
新鲜的 7D state 才会标记为 ready。策略 launch 为 30 Hz 异步 MuJoCo 相机配置
`image_max_age_ms:=250`、`image_max_skew_ms:=50`；这是仿真 adapter 的有界观测门限，不改变模型、RTC、
scheduler 或 300 ms 推理 fail-closed 限制。需要观察 relay 指标时，在终端 B 追加
`relay_timing_log_period_s:=1.0`。停止 Terminal B 后，bridge 状态应变为 `action_watchdog_hold` 并保持最后
接受的关节/夹爪目标；先停止 client，再关闭 viewer 或停止 bridge。

正常运行时，`ros2 node list` 应包含 `/smolvla_mujoco_bridge`、`/smolvla_observation_relay` 和
`/smolvla_policy_client`。Terminal B 的 relay 日志应显示约 30 `pairs/writes` 每秒。policy 退出后 launch 会
自动停止 relay 并 unlink 共享内存段，因此停止后 `ls` 找不到该路径是预期清理结果。审计的最终原因可检查：

```bash
latest=$(ls -dt autonomy_runs/run_* | head -1)
rg -n '"event": "(dispatch|stop)"|runtime_timeout|inference_timeout|sensor_not_ready' \
  "$latest/events.jsonl"
```

短时 smoke test 的期望 stop reason 是 `runtime_timeout`；出现 `sensor_not_ready` 或 `inference_timeout` 时，保留
Terminal A/B 的完整日志再排查，不要放宽 300 ms 推理保护。

若出现 `shared-memory RGB observation is stale`，policy 日志会同时给出 `generation`、`captured_age_ns` 和
`received_age_ns`。`received_age_ns` 也超限表示 relay/共享内存确实未更新；只有 `captured_age_ns` 超限则表示
需检查 source timestamp 到本机单调时钟的转换。两种情况都先保留 `relay_timing_log_period_s:=1.0` 的完整日志，
不要直接提高 `image_max_age_ms`。

更多 topic、故障诊断和后续真机/双臂边界见 [docs/OPERATION.md](docs/OPERATION.md) 与
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## Raw 回退与公平对比

只有在对比传输层或排查 JPEG 编解码时才使用 raw。两个进程的参数必须一致；混用会导致 policy 没有 RGB
订阅而安全退出。raw 保持旧 topic 名称和旧 payload，适合作为功能回退，但在本机双相机下会造成明显的
DDS delivery gap，因此不能用 raw 的低帧率判断 MuJoCo、viewer 或 TensorRT 性能。

```bash
# Terminal A
ros2 launch smolvla_mujoco_bridge mujoco_bridge.launch.py \
  viewer:=true image_transport:=raw

# Terminal B：在所选 CUDA/TRT 命令（simulation_policy.launch.py）末尾追加
image_transport:=raw
```

默认 JPEG 的 topic 是 `/smolvla_sim/camera/{wrist,external}/image_compressed`，类型为
`sensor_msgs/CompressedImage`；raw 回退为原有的 `.../image_raw`，类型为 `sensor_msgs/Image`，并恢复
`BEST_EFFORT` QoS。对将来的真实 ROS 相机集成，可显式传入 `image_max_age_ms:=100` 以恢复物理相机的
保守门限。
