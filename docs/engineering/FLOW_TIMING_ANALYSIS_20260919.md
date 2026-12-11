# 全流程耗时与线程等待分析（2026-09-19）

后续机制排查已完成，见 [EXECUTOR_ROOT_CAUSE_20260919.md](EXECUTOR_ROOT_CAUSE_20260919.md)：补充了原生 GIL 等待栈、订阅 pending 时关联事件仍在等待集的快照、无 MuJoCo/推理的最小复现，以及移除命令订阅事件等待项的针对性对照。下文保留第一轮测量和当时的结论边界。

## 已完成的诊断

新增可选择启用的全流程计时，未修改原 gello_teleop 推理、RTC、材料、动作或超时门限。Python 使用诊断启动目录中的 import hook 包装选定方法，原返回值和异常保持不变；C++ relay 通过 `SMOLVLA_TRACE_DIR` 启用计时，默认关闭。所有诊断运行在隔离 ROS domain 86、无 GUI 仿真中，不涉及真机。

覆盖：物理策略步／自适应拒绝次数、双相机渲染、JPEG 编码与 ROS publish、relay 收图／解码／配对／共享内存写入、Python 共享内存刷新与观测快照、worker 提交／领取／预处理／G1／每次 G2／结果读取、动作发布和 audit 入队。

每个 span 记录 CLOCK_MONOTONIC 起止、线程 CPU 时间、PID/TID；图像记录 source ROS stamp、共享内存 generation、接收时间，推理记录 observed_ns/request_id/started_ns/finished_ns，以便跨进程关联。请求 ID 会在传感器恢复后重复，因此关联同时使用 observed_ns。相机对共用源时间戳，传输统计以“最后一次 publish 完成→最后一幅图回调进入”为单位，并非精确的逐相机 DDS 内部时间。

同时每 200 ms 采样所启动进程树的 /proc：各线程运行时间、可运行但等待 CPU 的 runqueue 时间、自愿／非自愿切换、wchan，以及进程 I/O 字节计数；nvidia-smi 每 500 ms 记录利用率和显存。Python span 限制 250,000 条／进程，relay 限制 100,000 条，先缓存内存，正常退出落盘，元数据报告 dropped。强制 SIGKILL 时内存 trace 可能丢失。

墙钟减线程 CPU **不能直接叫作 I/O 时间**：其中可能有 GPU 等待、GIL、锁、休眠和调度。GPU 驱动主动等待也可能消耗线程 CPU，因此线程 CPU 占比高不等于模型在 CPU 上推理。嵌套 span 为包含时间，不能跨层相加。

## 默认 executor 的结果

`docs/flow-trace-20260919/`：控制 20 秒结束于设定的 runtime_timeout，24 次 sensor pause，bridge 存活。另一次带线程栈采样的默认配置 `docs/flow-trace-stacks-20260919/` 很快以 inference_timeout 退出，复现了故障。

20 秒控制窗口主要阶段（毫秒）：

| 阶段 | 墙钟 P50 | 墙钟 P95 | 最大 | 线程 CPU P50 |
|---|---:|---:|---:|---:|
| 物理推进 10 ms | 27.77 | 222.74 | 727.96 | 16.28 |
| 双相机渲染 | 2.17 | 25.84 | 207.25 | 2.07 |
| JPEG 编码／张 | 0.59 | 1.25 | 41.48 | 0.59 |
| relay 解码／张 | 2.20 | 2.68 | 5.38 | 2.19 |
| relay 配对／组装 | 0.30 | 1.20 | 1.61 | 0.30 |
| relay 共享内存写入 | 0.15 | 0.27 | 0.28 | 0.15 |
| Python 观测 snapshot | 0.36 | 0.89 | 1.54 | 0.36 |
| worker 图像预处理／张 | 0.75 | 1.45 | 1.62 | 0.75 |
| G1 | 77.03 | 78.96 | 79.80 | 77.02 |
| G2／次（每 chunk 10 次） | 4.98 | 5.52 | 6.19 | 4.98 |
| 完整 chunk 计算 | 129.05 | 131.56 | 133.30 | 129.04 |
| ROS 动作 step | 0.16 | 0.25 | 0.51 | 0.16 |

极端物理步 727.96 ms 中，线程 CPU 仅 32.00 ms；该步的累计自适应拒绝数为 0。该样本的长尾不是细分重算造成，也不是模型推理突然变慢。

bridge 的 ROS executor 线程在约 20 秒内运行 14.17 CPU 秒；物理主线程运行 5.63 CPU 秒，却发生约 128,794 次自愿切换，采样多数在 futex 等待。物理主线程 runqueue 等待合计约 12.9 ms，远小于累计丢失的时间，不能简单归因于所有 CPU 核被占满。额外栈采样将高消耗线程定位到 `smolvla-bridge-ros` 的 rclpy executor wait-set 路径；这不是 native/GIL 调用栈的最终证明，但给出了具体对照对象。

请求延迟分解示例（另一默认配置故障运行中被交给 controller 的结果）：观测在提交时已老化 **201.97 ms**；提交到 worker 开始 **0.70 ms**；worker 计算 **132.68 ms**；完成到读取 **6.81 ms**；总计 **342.16 ms**。因此此前 observation_to_finish 日志不能被称为纯推理耗时。

恢复期间旧结果可能晚很久才被取出并丢弃。分析 JSON 标记 `delivered_to_controller`；缺少可关联外层事件时为 null，不把这类晚读旧结果当作已执行动作。20 秒窗口内进程磁盘 read_bytes 均为 0；写入主要是 policy audit 约 2.2 MB。结合解码、共享内存和消息发布的短时耗时，未发现磁盘 I/O 是主导瓶颈的证据。

## 单线程 executor 诊断对照

仅在诊断 import hook 内将 **bridge 的后台 ROS executor** 换成 SingleThreadedExecutor；物理仍在主线程，policy/relay/模型/材料/阈值不变。并未修改默认 bridge 启动代码。

`docs/flow-trace-single-20260919/` 连续 30 秒到达 runtime_timeout，**0 次 sensor pause**，无物理崩溃。

| 指标 | 默认多线程（20 秒） | 单线程对照（30 秒） |
|---|---:|---:|
| 物理步 P50 | 27.77 ms | 16.13 ms |
| 物理步 P95 | 222.74 ms | 21.44 ms |
| 物理步最大 | 727.96 ms | 31.85 ms |
| 双相机渲染 P95 | 25.84 ms | 5.69 ms |
| sensor pause | 24 | 0 |

这支持“bridge 多线程 executor 与仿真主线程存在严重相互干扰”的判断，是当前最明确的修复方向。具体 GIL／native wait-set 同步机制仍未完全定位。测试不是同一动作录像回放，在线策略轨迹会随时序改变；也不能由 30 秒无超时证明已达到 100 Hz 或抓取成功。

## 文件与复现

- 运行：`scripts/profile_softbody_flow.py --models <onnx目录> --output <新目录> --seconds 20`。使用现有 policy Conda、ROS、工作区与 GPU 动态库环境。
- 单线程诊断：在上述命令前加 `SMOLVLA_TRACE_BRIDGE_EXECUTOR=single`。
- 栈采样：加 `SMOLVLA_TRACE_STACKS=1`。
- 不注入 span：`--no-trace`，仍保留 /proc 与 GPU 采样；分析器需要有 span 的运行。
- 分析：`.venv-mujoco313/bin/python scripts/analyze_softbody_flow.py <结果目录>`。
- 各目录 `analysis.json` 保存阶段统计、逐请求分解、线程与 I/O 汇总；`timeline.json` 可导入 Chrome trace/Perfetto 查看跨进程时间轴；`spans/*.jsonl` 为原始事件，`proc.jsonl` 为系统采样。

验证：Python wrapper 的返回／异常透明性与 wall/CPU 分离测试通过；relay 18 项测试通过，普通 colcon 构建通过。诊断有开销，绝对值应结合无诊断运行复核；本次同类计时对照中的数量级改善更有判断价值。

## 90 秒重复验证

`docs/flow-trace-single-long-20260919/`：同样仅启用诊断单线程 executor，连续 90 秒到达 runtime_timeout，0 次 sensor pause，无 inference_timeout，bridge 存活；未开启栈采样。

- `compute_action_chunk_full`：P50/P95/max = 132.02/134.51/136.06 ms。
- `step`：P50/P95/max = 15.43/20.04/48.12 ms。
- `rgb_pair`：P50/P95/max = 2.05/5.61/6.83 ms。

这进一步支持 executor 调整方向，但没有证明已实现 100 Hz 物理实时率或成功抓取。默认 bridge 尚未切换 executor；Python 诊断 hook 仅由本诊断脚本给子进程注入。
