# 15000 RTC 本机资源与采样测试报告

日期：2026-09-22。结论：**冻结基础模型的单环境同步零残差采样已跑通，当前显存有余量；可以继续实现 PPO 训练管线。尚未运行 PPO rollout buffer/optimizer，因此不把本报告写成训练验收。**

主结果采用显式渲染预热后的两次 30 秒回合。另保留此前三次 30 秒回合用于首次渲染行为与性能对照。总计 5 个长回合、150 秒仿真时间、3000 transitions、15000 次 10 ms bridge step；这些数字不包含短冒烟、reset settling 和集成测试，也不是基础模型 checkpoint 的训练步数。

## 1. 主要实测结果

| 指标 | 显式渲染预热后的主结果 |
|---|---:|
| 测试规模 | 2 × 30 秒仿真；1200 transitions、6000 bridge step |
| 采样墙钟总时间 | 111.865 秒 |
| 平均采样速度 | **10.727 transitions/s** |
| 两回合分别 | 10.754 / 10.701 transitions/s |
| 物理 bridge 吞吐（含整条闭环成本） | 53.64 step/s |
| 仿真实时率 | 0.536，即约 1.86 秒墙钟推进 1 秒仿真 |
| 整卡显存中位 / 采样峰值 | **2685 / 2697 MiB**（约 2.62 / 2.63 GiB） |
| 测试进程 RSS 合计峰值 | **8063.7 MiB，约 7.87 GiB** |
| GPU 温度采样峰值 | 47 °C |
| 基础推理延迟 P50 / P95 | **122.76 / 134.32 ms**，120 次真实图像推理 |
| 双相机渲染延迟 P50 / P95 | **1.96 / 2.41 ms**，已预热 |
| 每 10 ms 物理推进的耗时 P50 | 两回合分别 14.44 / 14.55 ms |
| 每 10 ms 物理推进的耗时 P95 | 两回合分别 19.81 / 19.86 ms |
| OOM / 致命物理错误 | 0 / 0 |
| 契约与真实软体集成测试 | 5 项通过 |

显存来自独立采样进程的 nvidia-smi **整卡**读数，包含桌面程序；开始时整卡约 340 MiB。采样约每 0.5 秒一次，是采样峰值，不保证捕获更短瞬时尖峰。RSS 合计可能重复计算共享页。主运行期间主机 available RAM 最低约 10.54 GiB；主机 swap 已有占用并从约 2523 增至 2555 MiB，不能当作测试进程独占 swap。

按分项耗时估算，物理推进约占采样墙钟的 84%，基础模型推理约占 13%；其余包含渲染、通信、指标与数据持久化。当前瓶颈主要是 CPU 柔性体推进，不能靠给小型 PPO MLP 使用 GPU 来消除。

## 2. 启动与稳态必须分开

| 阶段 | 实测 |
|---|---|
| 第一次有效 GPU 启动：空缓存构建 + 模型加载 | 59.10 秒 |
| 其后已有缓存的加载 | 原三回合运行 14.92 秒；主运行 10.63 秒 |
| 主运行 warmup + reference self-test | 0.423 秒 |
| 主运行仿真进程启动 | 1.151 秒 |
| 首次双相机渲染预热 | 0.415 秒；放在采样计时外 |
| 每回合 reset（含原有 settling） | 约 0.67 秒 |
| 主运行从资源监测启动到结束 | 129.23 秒，包括哈希、加载、自测、reset 等 |

本轮各有效 GPU 测试中，最高测试进程 RSS 合计出现在首次引擎构建/加载，约 **9889 MiB（9.66 GiB）**，高于主运行稳态。需要为启动 CPU 内存保留余量。

15000 模型的两个 ONNX 和 norm.npz 的 SHA256 实算均匹配配置。TRT FP32 provider 验证通过，reference 自测最大绝对误差约 **0.0002371**，小于原 runtime 0.02 容差。缓存新增于该模型专属 `onnx/engines/ort_trt_fp32`，两个 engine 约 1.3 GiB；没有覆盖 ONNX 权重。

## 3. 测试配置与边界

- RTX 4060 Laptop GPU，8188 MiB；i7-13650HX；约 23 GiB 系统内存。
- 基础模型：`smolvla_edge_pick_banana_gripper_smolvla_50ep_015000steps_7d_rtc_20260818/onnx`。
- 推理使用既有 `smolvla_ur5e`；物理使用既有 patched `.venv-mujoco313`；没有安装/升级依赖。
- 单环境、无 viewer、真实 wrist/external 两路 RGB；香蕉与两侧指垫保持柔性体。
- 模型动作点 50 Hz，100 Hz 插值下发，2 Hz 仿真时间重推理；每 5 个 bridge step 形成一个 20 Hz transition。
- 推理期间物理暂停，RTC delay=0；每次重推理消费上个 normalized chunk 的 25 个模型点。复用原 scheduler，无二次 RTC 平滑。
- 零残差；闭合度按 ROS 后端语义裁剪 [0,1]，关节按原环境范围裁剪，未新增限速器。不是 PPO 已经学出的动作。
- 采样速度包含推理、物理、IPC、指标、JPEG/NPZ/JSONL 写盘；不含启动、reset、显式渲染预热、PPO 更新和额外评估。
- 固定布局与相同 diffusion seed=0。它们是重复性/性能测试，不是独立场景测试，也不是正式成功率估计。
- 没有启动 ROS 控制发布或连接真机；所有本次测试进程均自行退出。

## 4. 本轮发现及处理

### GPU 动态库路径

最初直接调用推理解释器时未设置动态库路径，ORT 找不到 `libcublas.so.13`，自动回退后被显式 provider 检查拒绝。依赖已在本机，无需重新安装。新增 `scripts/run_rl_baseline.sh` 按原 README 设置 CUDA/cuDNN/TensorRT 库路径后启动。失败运行保留于 `rl-15000-resource-20260922-smoke/`，不计入 GPU 指标。

### MuJoCo flex 命名接口

新探针最初使用当前绑定不提供的 `model.flex()`，已改为项目已有的 `mj_name2id(..., mjOBJ_FLEX, name)`，并检查 ID 有效。真实仿真集成测试覆盖 reset、相机、5 步时间差与重复图像。该脚本错误及当时已通过的模型自测数据保留于 `rl-15000-resource-20260922-smoke-gpu/`。

### 首次渲染差异与重复性

最初三回合的第一个回合没有丢弃首次渲染帧。其初始机器人状态与后续回合相同，但初始图像不同；首个动作块最大差约 0.0007993。第一回合香蕉最低点曾离桌约 103 mm，而后两回合最大仅约 3.52 mm。不能把它们混在一起宣称同输入的成功率。

独立测试在不推进物理的情况下连续渲染：腕部图像一致，外部相机首次与后续帧最大像素差 2/255，平均绝对差约 0.01061/255。后续帧及再次 reset 后帧一致。底层渲染首次差异的具体内部原因未进一步定位；数据足以要求丢弃预热帧，但不证明此前所有抓取差异只有这一原因。

已在探针每回合采样前显式渲染并丢弃一帧。补跑两个回合：全部 60 个动作块、60 帧 JPEG，以及每个 10 ms 记录的 q、qdot、香蕉几何中心、raw action 和 applied control 都一致。这只是本次固定条件下复现，不保证跨机器/版本逐位一致。

## 5. 物理与任务表现

主运行两回合均未达到 30 mm 提起门槛：最低点最大离桌约 3.52 mm，连续 30 mm + 双指接触保持时间均为 0。因此 **资源测试通过不等于抓取通过，更不等于完整白纸放置成功**。没有实现完整放置成功判据，也没有计算其成功率。

原有自适应保护在主运行两回合各拒绝并重试 7 次子步，随后健康推进；计数器为环境生命周期累计，日志末值 7、14，不应解读为第二回合又发生 14 次。没有致命翻转、NaN、回合中止或失败快照。6000 行物理记录有限，时钟最大误差约 1.43e-11 秒。

左右指垫—香蕉单接触法向力幅值总和的峰值分别约 42.99/43.71 N，最低点最小离桌值约 -2.15 mm。这些是接触诊断；不是净向上支撑力、实物标定夹力或经过验证的安全阈值。未根据后续张爪动作推断掉落原因。

后续在 RL 开始前仍需检查：±0.02 rad / ±0.10 闭合度的残差是否足以改善该预热后的基线；奖励/终止状态机、Gymnasium/SB3 包装和 PPO 保存重载还未实现。

## 6. 对训练预算的意义

按主运行 10.727 transitions/s 仅外推相同采样成本：

| 采样数 | 估算时间 |
|---|---:|
| 2048 | 3.18 分钟 |
| 20000 | 31.07 分钟 |
| 100000 | 155.37 分钟（约 2.59 小时） |

还需加启动、reset、PPO 更新、评估和可能的长时降频成本。策略改变接触状态也可能改变物理计算量。这不是已测得的 PPO 训练时间。

建议继续单环境、唯一 GPU 基础模型、CPU 小型 PPO；本轮没有理由为了显存立即换 GPU，也没有测量证明多环境会提高整体吞吐。实际 PPO 管线完成后仍须测 rollout/update 峰值，再跑 2048 transitions 验证。

## 7. 文件、回放与复现

主结果：[预热后完整数据](../rl-15000-resource-20260922-warmed)，其中：

- [summary.json](../rl-15000-resource-20260922-warmed/summary.json)：阶段耗时与逐回合汇总。
- [measured_metrics.json](../rl-15000-resource-20260922-warmed/measured_metrics.json)：主指标。
- [resources.csv](../rl-15000-resource-20260922-warmed/resources.csv) / [原始资源 JSONL](../rl-15000-resource-20260922-warmed/resources.jsonl)：显存、RSS、CPU、GPU 温度/功率等。
- [manifest.json](../rl-15000-resource-20260922-warmed/manifest.json) / [provenance.json](../rl-15000-resource-20260922-warmed/provenance.json)：模型哈希、版本、硬件、软件包清单、材料/标定/源码哈希；source_snapshot 保存探针源文件。
- [audit.json](../rl-15000-resource-20260922-warmed/audit.json) / [重复性结果](../rl-15000-resource-20260922-warmed/repeatability.json) / [测试日志](../rl-15000-resource-20260922-warmed/tests.log)：计数、时钟、有限值与复现核验。
- 每个 `episode_*_physics.jsonl` 保存 10 ms 粒度动作/反馈/香蕉位置/接触；`episode_*_transitions.jsonl` 保存采样耗时；images 内包含双相机 JPEG 与策略状态/chunk NPZ。
- [预热后回合视频](../rl-15000-resource-20260922-warmed/episode_00.mp4)，左腕部、右外部相机，原始视觉采样 2 Hz；视频插帧重复到 20 fps，不能用于判断 10 ms 事件顺序。

对照：[原三回合](../rl-15000-resource-20260922)、[未预热首回合视频](../rl-15000-resource-20260922/episode_00.mp4)、[首帧差异诊断](../rl-15000-resource-20260922-render-diagnostic/comparison.json)、[通过的短冒烟](../rl-15000-resource-20260922-smoke-fixed)。

复现时必须使用一个尚不存在的输出目录：

```bash
cd /home/kaly-guo/CodeSpcae/smolvla_ros2_ws
bash scripts/run_rl_baseline.sh --output docs/rl-resource-new-run --episodes 3 --transitions 600
.venv-mujoco313/bin/python -m unittest discover -s scripts/rl_probe -p 'test_*.py'
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python scripts/rl_probe/summarize.py docs/rl-resource-new-run
```

本轮只增加独立探针、测试、报告和模型专属 TRT 缓存；保留原仿真、RTC、执行器及硬件代码。
