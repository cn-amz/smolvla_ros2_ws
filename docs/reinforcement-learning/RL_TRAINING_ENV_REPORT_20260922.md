# 残差 PPO 训练环境建立与验证

后续进展：保守范围接触控制器现已通过2048步短训与保存重载，见[接触稳定性报告](../engineering/RL_CONTACT_STABILITY_REPORT_20260922.md)。下文保留初次验收的历史结果。

日期：2026-09-22。**环境已建立并完成一次真实 PPO 更新，但柔性体在探索时仍会触发保护，2048步验证未完成。暂停扩大训练，保留所有失败证据。**

## 精度与“变快”的解释

没有开启 FP16。基线与新训练 worker 都显式传入 `trt_fp16=False`，复用 `onnx/engines/ort_trt_fp32`。这是运行配置声明，没有逐层审计 TensorRT 内核精度，不能额外声称禁用了 TF32。

约123 ms是完整50点动作块的计算延迟，与此前离线128–135 ms相近。10.73 transition/s是零残差环境采样速度，每10个transition才推理一次；不是每秒10.73次基础模型推理。同步路径绕过ROS/DDS/JPEG传输和异步排队，推理期间暂停物理；其仿真实时率约0.536，仍慢于实时，不能和在线观测到动作的总延迟混为一谈。

## 已建立的内容

- 独立 `.venv-rl`：Python 3.12，`torch 2.11.0+cpu`、`stable-baselines3 2.7.0`、`gymnasium 1.2.0`、`numpy 2.2.6`；pip check通过，完整版本见 [requirements-lock.txt](../../rl/requirements-lock.txt)。原推理和patched MuJoCo环境未升级。
- [环境与协议](../../rl/banana_residual/env.py)：Gymnasium API，70维特权状态，7维有限残差，30秒超时与真实终止分离。
- [基础模型 worker](../../rl/banana_residual/worker.py)：唯一GPU模型，保留50Hz模型点/100Hz下发/2Hz推理，仿真逻辑时间RTC、reset清理和渲染预热；物理仍由既有patched运行时执行。
- [残差与任务判据](../../rl/banana_residual/core.py)：残差幅度/变化率、每10ms更新提起保持状态、奖励分项。尚未实现完整放置奖励或标定后的碰撞/过压惩罚。
- [训练入口](../../scripts/train_residual_ppo.py)：CPU MLP PPO、观测归一化、健康性检查、资源采样、日志及保存/重载路径。
- [使用说明](../../rl/README.md)与[默认保守配置](../../rl/configs/residual_ppo_15000_conservative.json)。默认范围为关节±0.004rad、闭合度±0.02，**仍不是已验证可长训练的安全范围**。

当前观测含仿真物体位置和接触力，仅用于仿真训练，不能直接部署真机。图像只留在基础推理/磁盘诊断路径，不进入PPO buffer。

## 验证结果

| 检查 | 结果 |
|---|---|
| learner依赖一致性 | 通过；CPU PyTorch的`torch.version.cuda`为None |
| 单元测试 | 10项通过，包括动作边界、状态机、超时语义、SB3保留字段与CPU checkpoint保存重载 |
| 原物理接口集成测试 | 5项通过；保留原行为，仅新增按需返回5个物理指标的字段 |
| SB3 `check_env` | 通过 |
| 新环境零残差短测试 | 两个1秒回合通过 |
| 新环境零残差完整对照 | 30秒、3000行物理轨迹的q、实际控制与香蕉中心均和此前预热基线一致，最大差0 |
| PPO第一次健康采样批次 | 512 transitions，buffer中observation/action/reward/log-prob/advantage/return有限 |
| PPO真实参数更新 | 完成1批；因KL门限提前结束本批后续epoch，实际`n_updates=1` |
| 更新耗时 | 约0.224秒；learner RSS约370.3→375.1 MiB |
| 本次健康训练transition总数 | 927；其中512用于完成的更新，后415未形成下一完整更新批次 |
| 2048步、机器人checkpoint重载与最终评估 | **未完成**，因物理保护停止 |

训练运行中的整卡显存采样峰值 **2725 MiB（约2.66 GiB）**，测试进程RSS合计峰值 **8450.7 MiB（约8.25 GiB）**。RSS合计可能重复计共享页，显存是含桌面的整卡读数。CPU PPO不是当前显存瓶颈；500ms资源采样可能漏掉短更新阶段的瞬时峰值，另存每次更新前后learner RSS。

[资源与奖励曲线](../rl-ppo-2048-verified-20260922/resource-and-reward.png)展示采样、第一次更新及保护停止的位置，不是收敛曲线。

## 三次尝试及失败原因

### 1. 原候选范围的固定残差预检

固定增加0.05闭合度，在约8.2秒回合时间（MjData.time约8.699秒，包含0.5秒settling）触发自适应子步上限。最小子步为1.5625e-5秒，拒绝试探的最小体积比约0.0003089。

[失败数据](../rl-ppo-2048-20260922)、[重放结果](../rl-ppo-2048-20260922/failure-replay.json)保留；原因、时间、qpos、qvel均重现。该回合在优化器更新之前终止。

### 2. 缩小范围与接口日志问题

把所有残差幅度缩至20%，固定增加0.01闭合度：在19.1秒达到离桌至少30mm、双侧接触且无桌面支撑、连续保持2秒的子任务条件，最高离桌约82mm。这是固定规则的单次结果，不是学习成果或完整放置成功。

随后最初一次PPO集成尝试在512个健康transition后写日志失败：环境的`info['episode']`是整数，但SB3保留该字段存统计字典。已改成`episode_id`并增加SB3 Monitor及回归测试。[此轮数据](../rl-ppo-2048-conservative-20260922)保留；未把这次日志故障归因于物理或模型。

### 3. 修复接口后的真实PPO尝试

复用了上一轮已通过的物理/零残差预检证据（配置及worker/core源哈希一致），重新运行SB3环境检查。第一训练回合380步（19秒）达到保持子任务；注意它发生在第一次512样本更新之前，来自初始随机残差策略，不能归因为PPO已经学会抓取。

第一批更新通过有限值检查。第二训练回合记录547个完整transition后，在约27.4秒回合时间再次触发自适应子步上限；拒绝试探最小体积比约0.0009082。没有将失败step伪装成健康转移送入PPO，也没有继续优化剩余不完整buffer。

[本轮数据](../rl-ppo-2048-verified-20260922)、[审计摘要](../rl-ppo-2048-verified-20260922/audit.json)、[更新日志](../rl-ppo-2048-verified-20260922/updates.jsonl)、[资源JSONL](../rl-ppo-2048-verified-20260922/resources.jsonl)、[失败重放](../rl-ppo-2048-verified-20260922/failure-replay.json)。第二次物理失败同样完整重现。

两次物理失败都是受压变化触发的数值保护，不是显存不足；没有移除反转保护、修改材料或添加吸附。具体接触几何/受力原因尚未完成诊断。

## checkpoint状态必须区分

本次失败运行只留有第一批**更新前**的`latest_pre_update.zip`，核验为`num_timesteps=512`、`n_updates=0`、optimizer state为空。因此它是初始策略，不能作为已训练残差模型使用。已完成的那次更新没有在故障前保存下来，本轮没有可交付的已训练机器人策略。

对此已补上[每次健康更新后成对保存](../../rl/banana_residual/checkpoint.py)：`update_N.zip` + `update_N_vecnormalize.pkl`，写完后原子更新`checkpoint_latest.json`。新增保存、optimizer恢复、归一化mean/var/count和确定性动作一致性通过CPU Pendulum单元测试。该测试只证明保存逻辑，不冒充机器人短训练或评估通过；修复后没有再启动机器人训练。

## 下一步

训练软件接口已具备，当前阻塞点是**非零残差探索下的柔性体稳定性**。先使用已重现的快照定位接触/压缩问题或验证更合适的动作约束，再恢复2048步验证。保留零残差、固定+0.01闭合度和学习残差三组对照，不直接扩大到2万步。

所有试验只在仿真中运行。原`gello_teleop`推理/RTC、软体执行器和硬件控制代码均未修改。
