# 基于 15000 步 SmolVLA 的仿真强化学习交接

日期：2026-09-21。状态：交接与实施建议；尚未安装 RL 依赖、实现 PPO 环境或启动训练。下个会话应直接检查环境、建立基线、实现并验证第一轮训练，不要把本文当成已验证的训练结果。

## 1. 用户目标与范围

用户希望从 **15000 步初始权重**开始，在当前 MuJoCo 香蕉抓取环境中尝试 PPO，硬件只有约 8 GB 显存。最终任务沿用模型配置：`pick the banana and place it on the white paper`。当前重点失败是提起后香蕉掉落。

用户明确补充：**先掉落，夹爪之后才主动张开**。不能再把日志里后续张开指令直接解释成掉落原因。也不能断言纯粹是摩擦或纯粹是模型能力；目前没有同步接触力、香蕉位姿数据确定原因。

推荐第一阶段：冻结 15000 步 SmolVLA，用小型 **残差 PPO** 学习动作修正。它是“基础模型 + 新策略”的组合，不是直接更新 SmolVLA 权重。用户授权的是开展仿真 RL；残差方案是当前资源下的实施建议，并非用户已经确认的全部设计细节。开始时明确告知这一边界即可。

先完成提起并保持的子任务，再扩展到白纸区域放置；子任务成功不能写成全任务成功。禁止真机训练或自动部署到真机。

## 2. 已核实的模型与硬件

工作区：`/home/kaly-guo/CodeSpcae/smolvla_ros2_ws`，不是 Git 仓库，不要擅自初始化、重置。原项目：`/home/kaly-guo/CodeSpcae/gello_teleop`。避免改动原项目的推理、RTC 和硬件代码；RL 适配器放工作区内。

**基础模型首选完整的 15000 步 RTC 部署包：**

```text
/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_pick_banana_gripper_smolvla_50ep_015000steps_7d_rtc_20260818/onnx
```

已读取其 `deploy_config.json`：

- ckpt：`/home/public_wx/ghl/smolvla/train/run_gripper/checkpoints/015000/pretrained_model`（训练机器路径，不代表本机存在）。
- 数据标签：`pick_banana_gripper@50ep/59980frames`；50ep 是 50 条轨迹，不是 50 个 epoch。
- action_dim=7，chunk_size=50，num_steps=10，fps=50，opset=18，RTC enabled。
- `num_steps=10` 是推理去噪步数，不能解读为训练更新步数。
- ONNX 与 `norm.npz` 的期望 SHA256 在配置中；启动前实际计算并核对。

`gello_teleop/smolvla_edge_deploy/onnx` 也是 15000 checkpoint 的部署目录，但配置是旧版 opset=17、没有 RTC 字段。不要与上面的 RTC 包混用。最近成功抓取/性能验证主要使用 **foveated 30000**，不能把其成绩当成 15000 基线。uniform_sparse 包缺配置和归一化文件，不是本任务起点。

2026-09-21 实查 GPU：**NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB**；查询瞬间使用 535 MiB，仅为空闲现场快照，不是训练峰值。本地原项目浅层搜索未发现 safetensors，不能据此断言全机没有训练权重。ONNX 部署包不直接提供常规 PyTorch PPO 更新接口；若以后要微调基础模型，需要对应可训练 checkpoint 和算法适配。

## 3. 8 GB 的实施策略与资源验证

优先单环境、无 viewer、保留基础策略所需的两路离屏 RGB。GPU 只放一份 ONNX/TRT 基础模型，PPO 使用 CPU 小 MLP，rollout 保存低维状态，不保存整段 RGB。SB3 官方说明 MLP PPO 适合尝试 CPU：<https://stable-baselines3.readthedocs.io/en/v2.7.0/modules/ppo.html>。

8 GB **有尝试价值，但还未测定可行峰值**。原有 30000 模型已能推理并运行仿真，不等于新的训练组合自动满足显存要求。先测加载、TRT 构建、预热、推理+渲染、PPO rollout/update 五个阶段的显存、RSS、耗时。PPO 在 CPU 训练不应再初始化一份 GPU 模型。

- 使用模型专属 `onnx/engines/ort_trt_fp32` 缓存；初次构建单独计时，不能当稳态吞吐。
- 先沿用 FP32；若显存不够，测 CUDA EP 或经自测验证的 FP16，逐项对比，不静默改精度。
- 若环境不兼容，仿真沿用已有解释器、推理沿用已有 worker，以 request_id/episode_id 隔离请求。不要复制每个环境一个 GPU worker。
- 不预先上多环境；先测每秒物理步、每秒 RL transition，再估算训练墙钟时间。MuJoCo 柔性体主要在 CPU 上，显存够不代表训练快。

## 4. 当前环境与必须保留的修复

仿真解释器：工作区 `.venv-mujoco313/bin/python`，已修补 MuJoCo 3.13.0；策略环境：Conda `smolvla_ur5e`。ROS：Jazzy。不要用 pip 安装依赖时覆盖 patched MuJoCo；不要升级现有推理环境的整套依赖。先记录版本、依赖和解释器路径；必要时隔离 RL 环境并保留现有运行时。

构建 ROS 包使用普通 `colcon build`，不要 `--symlink-install`，此前引起过包元数据不可见。

必读文档：

- [执行器修复与验证](../engineering/EXECUTOR_FIX_20260919.md)
- [执行器根因](../engineering/EXECUTOR_ROOT_CAUSE_20260919.md)
- [软体交接](HANDOFF_SOFTBODY_GRASP_20260917.md)（历史起点，最新状态以修复报告和当前代码为准）
- [公开参数与性能分析](../engineering/PUBLIC_PARAMETERS_AND_CONTENTION_20260919.md)

原先 ROS Python MultiThreadedExecutor 的空转/GIL 竞争已通过桥接侧 SingleThreadedExecutor 修复；物理/viewer 仍在主线程。两次独立 90 秒 headless 验证无 sensor pause，不能说等同于连续 180 秒或全任务成功。不要为 RL 改回多线程 executor。

柔性体是香蕉 + 两侧指垫，共 3 个 flex；已有旋转初始化补丁、接触过滤、压缩响应、自适应子步/回滚。禁止去掉反转保护、用刚体替换香蕉、加隐藏吸附/weld 或直接移动物体来制造成功。

## 5. 可复用的代码入口

相对工作区路径：

| 文件 | 用途 |
|---|---|
| `src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/scene.py` | `FruitScene`，reset/state/step/rgb_pair；step 推进 10 ms 仿真时间 |
| `src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/softbody_environment.py` | `SoftBodyEnvironment`，MuJoCo data/model、柔性体安全检查 |
| `src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/gripper_environment.py` | 实际夹爪反馈；闭合度不是线性毫米开度 |
| `scripts/probe_softbody_robot_grasp.py` | 机械臂接近/夹紧/提起/保持/释放，flex 顶点位置提取示例 |
| `scripts/profile_softbody_flow.py` | 隔离 ROS domain 的性能测量，owned-process 清理 |
| `src/smolvla_policy_client/smolvla_policy_client/ros_backend.py` | 动作单位映射与 ROS 发布 |

原项目只读参考：`smolvla_edge_deploy/edge/runtime.py` 的 warmup/self_test/compute_action_chunk_full；`edge/inference_worker.py` 和现有 RTC 调度代码。

机器人动作是 6 个绝对关节目标（rad）+ 夹爪闭合度 [0,1]，0 开、1 闭；执行器 control = 255 × 闭合度。不得把第 7 维当作牛顿或毫米。

`FruitScene` 不公开物理对象。RL 若需特权指标，应在新适配层明确持有传入的 `SoftBodyEnvironment`，同时给 `FruitScene(environment=...)`；构造路径需检查与生产路径初始化等价，尤其 steps_per_policy、布局、相机和 reset。不要在各处散落私有字段访问。

## 6. 建议训练架构与时间语义

```text
仿真 RGB + 机器人状态 → 冻结的 15000 RTC 策略 → 基础动作队列
机器人状态 + 当前基础动作 + 可选仿真特权状态 → CPU PPO → 有限残差
基础动作 + 残差 → 限幅/限速 → MuJoCo → 指标、奖励、下一观测
```

第一阶段可以直接 headless 调用仿真，训练过程不必经 ROS DDS 实时发布。但必须先验证零残差基线与原策略的动作、相机顺序、预处理、归一化、RTC 队列语义一致。

核心陷阱：已有 ROS 配置 control_hz=100、inference_hz=2、execution_points=50，导出配置 fps=50。不要机械地按 fps 播放 50 点，也不要偷偷改变到另一套调度。先读现有队列插值/时间实现，写明训练与部署怎样映射。

建议第一版 RL 决策 20 Hz，每个 residual action 保持 5 个 10 ms 仿真子步，基础关节目标仍按自身队列更新。基础推理以**仿真时间**触发，推理时暂停仿真，避免 GPU 墙钟抖动改变转移分布。必须记录这是同步训练模式，不能宣称自动等价于异步 ROS 部署；训练后回到 ROS 评估。

候选残差范围：每关节 ±0.02 rad，闭合度 ±0.10；这是起始实验值，不是已校准安全界限。限制最终关节范围、目标变化率与闭合度 [0,1]。记录原始残差、合成目标、裁剪后的目标，PPO log_prob 对采样残差计算，不对裁剪后执行动作伪造概率。零残差应保持基础动作。

reset 必须清除基础队列、RTC previous chunk、残差历史、成功计时、噪声 RNG 和迟到推理结果；episode_id 防止跨回合污染。

第一版可给 PPO 仿真中的香蕉相对夹爪位置/速度、接触等特权状态，目的是检验是否能学会稳定抓持。明确标记 privileged policy：这些量真机不可直接获得，不能声称可直接迁移；随后再考虑可观测状态策略或蒸馏。

## 7. 奖励、成功判据与诊断

先按真实模型命名解析桌面高度、目标纸面范围、夹爪坐标系，不能照抄旧 probe 的固定高度阈值。香蕉柔性体用顶点最低点/几何中心判断，不能假设有一个刚体自由关节代表全部香蕉。

提起子任务候选成功条件：香蕉最低点离桌面至少 30 mm，连续保持 2 s 仿真时间；首次满足一次性奖励。记录底部高度、相对夹爪位移、两侧接触力、实际闭合度、目标闭合度、arm q/qdot。接触力只统计指垫与香蕉，排除支架/金属碰撞，不直接将执行器力矩当夹持力。

全任务成功需香蕉落在白纸区域内、夹爪释放、物体稳定保持一段时间。只悬在白纸上方不能算完成。两个阶段分别记录成功率。

奖励先采用可审计的小组合：向目标进展（差分或 potential shaping）、一次性提起保持奖励、一次性放置成功奖励，掉落和碰撞惩罚、残差幅度/变化惩罚。记录每项分量。避免持续刷“握住”奖励而永远不释放，避免推到桌边/抛起瞬间刷高度分。

掉落定义要基于“曾稳定离桌”后的状态，不能把初始在桌面当掉落。滑动要结合接触阶段，搬运本身不是滑动。过压/应变阈值没有实测标定，先作为诊断，若用于奖励需写明来源和假设。

真实终止与时间截断按 Gymnasium API 区分；超时保留正确 bootstrap。数值失效不得作为普通健康状态继续训练；保存失败快照并单列统计，停止该回合，检查是否产生无效转移，重复失效时暂停长训练。参考：<https://gymnasium.farama.org/api/env/>。

## 8. 下个会话的实施清单

所有以下文件均为**计划新建**，现在不存在；不是可以直接运行的现有命令。

### A. 资源与 15000 基线

- [ ] 记录 GPU/CPU/RAM、解释器、包版本、模型实际 SHA256；检查对应 ONNX 外部数据文件、自测参考和缓存。
- [ ] 使用 15000 包 warmup/self_test；不得复用 30000 模型成绩。
- [ ] 新建 `scripts/rl_baseline.py`，输出 `docs/rl-15000-baseline-20260921/` 下的配置、逐步轨迹、视频、性能摘要。
- [ ] 固定一组初始状态评估，先小样本跑通，再至少 20 个测试回合。若 reset(seed) 未改变位置，明确称重复试验，不冒充不同场景。
- [ ] 记录完整 GPU 峰值、基础推理延迟、物理推进吞吐和失败分类；据实决定依赖隔离方案。

### B. 新建 RL 适配层与契约测试

建议目录 `rl/banana_residual/`，文件 `base_policy.py`（基础模型与队列）、`env.py`（Gymnasium 包装）、`metrics.py`（接触与任务判据）、`reward.py`（奖励分量），配置 `rl/configs/residual_ppo_15000.yaml`。

- [ ] 测试先行：零残差动作与基础动作一致；关节/夹爪单位正确；5 子步恰好推进 0.05 s 仿真时间；reset 清空旧队列；越界/非有限动作被拒绝或按明确契约限制。
- [ ] 测试奖励状态机：初始桌面非掉落；瞬间抬升非成功；连续 2 s 成功一次；时间截断与任务终止区分；释放到纸外不成功。
- [ ] 在真实柔性体单环境做短 rollout 和 Gymnasium/SB3 环境检查，确认无 NaN、无资源泄漏。
- [ ] 基础模型冻结，actor/critic 不得无意持有其计算图。RGB 留在基础推理路径，PPO buffer 只存低维输入。

### C. PPO 最小训练与评估

新建 `scripts/train_residual_ppo.py` 和 `scripts/evaluate_residual_ppo.py`。候选起点：PPO MlpPolicy、device=cpu、n_envs=1、网络 [128,128]、n_steps=512、batch_size=64、n_epochs=5、learning_rate=3e-4、gamma=0.99、gae_lambda=0.95、clip_range=0.2。全部是待验证超参数；长延迟放置任务应检查 gamma 的有效时间范围。

- [ ] 先训练 2048 个 RL transitions，验证 loss/advantage/log_prob 有限，保存并重新加载 checkpoint，确定性评估可重复。
- [ ] 保存 actor/critic、优化器（如框架支持）、观测/奖励归一化统计、配置、模型哈希与 seeds；评估冻结归一化，不继续更新统计。
- [ ] 根据实测吞吐报告 20000/100000 transitions 的预计墙钟时间；再开展第一轮 20000 transitions 试训，不能承诺该步数足够收敛。
- [ ] 区分训练 transition 数、PPO optimizer 更新数、物理子步数、原 SmolVLA checkpoint 的 15000 步。
- [ ] 在同一组固定测试初始状态上比较基础策略、零残差适配器、训练残差。记录提升前后成功率/样本数、掉落率、接触峰值、超时和数值失效；不只比较训练回报。
- [ ] 训练种子和测试种子分离；至少 20 回合只能作初步结论，报告置信区间，不把小样本改善夸大成稳定提升。

### D. 扩展与最终报告

- [ ] 提起保持有效后再加入搬运与释放，完整 episode 初态验收。使用接近抓取状态的 curriculum 时，保存完整 MjData 与基础策略历史，不能伪造夹住或只报告 curriculum 成功率。
- [ ] 后续才加窄范围摩擦/质量/材料随机化，先验证采样物理稳定；范围是鲁棒性假设，不是实物辨识结果。
- [ ] 最后接回 ROS 验证真实调度和延迟影响。保存 `docs/RL_RESIDUAL_PPO_15000_REPORT.md`，包括代码变化、环境、资源占用、训练曲线、对照视频、失败分析及未解决项。

## 9. 现有证据与避免重复误判

最近一次人工运行记录：`autonomy_runs/run_1789827278226275780/events.jsonl`，2026-09-19 22:14:38 开始控制，模型为 foveated 30000。包含 4581 dispatch、92 inference_result。18～22 秒夹爪闭合命令下降，用户确认先掉再张开。日志没有对应接触力、香蕉位置，无法补算物理掉落原因。

该轮已记录的控制阶段 step 平均约 17 ms，最大图像间隔约 83 ms；仿真正常退出附近图像停止，随后策略 sensor_recovery_timeout。不能仅看退出后的 timeout 就判断原执行器问题复发。

不更改用户运行中的进程；只清理自身创建的进程。无须为了普通可逆的模拟实验反复索要批准，但未经授权不要运行真机、发送外部消息或覆盖已有权重。

## 10. 给下一会话的启动语

> 请按 docs/HANDOFF_RESIDUAL_PPO_15000_20260921.md 开始工作。先核实 15000 RTC 包与 8 GB 显存资源，建立可复现的零残差基线，再实现 CPU 小 MLP 的残差 PPO 和第一轮仿真训练。基础 SmolVLA 冻结；明确这不是直接微调原权重。保留现有软体和执行器修复，先验证环境/奖励/时间语义，再扩大训练；以同条件成功率对照验收，不以训练回报代替成功。
