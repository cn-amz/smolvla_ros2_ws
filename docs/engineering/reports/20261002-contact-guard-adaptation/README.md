# 接触保护适配与协议冻结（2026-10-02）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261002-contact-guard-adaptation)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261002-contact-guard-adaptation/README.md)。

已完成 trilinear 保护协议适配和短闭环回归；没有启动 PPO 训练。物理终止、碰撞、材料、成功定义及残差范围均未改变。旧模型、旧证据与封存测试集保持不变。

## 修改与适用范围

- 新增 `contact_guard_protocol="trilinear_v1"`，要求体积测量为 `trilinear`；默认仍为 `legacy`，旧实验可复现。
- 每 10 ms 检查香蕉和两侧指垫的最小 J：严格低于 .60 时激活；全部严格高于 .70 才释放；处于边界或滞回区间时保持状态。
- 激活时仅限制夹爪闭合目标为 `min(requested, max(0, actual + clip((min_J-.62)*.5,-.04,-.01)))`。不修改六维手臂目标，不阻碍原本更大的开爪动作。
- 物理的 J<.5 终止、表面折叠/反转/非有限状态及自适应子步保护保持原样。控制保护提前介入，不是放宽物理有效域，也不是保证永不触及终止。
- .60/.70 是本次预先记录的控制候选阈值，不是经过材料标定的安全应变；本轮未搜索多个阈值来挑最高成功率。
- 训练、诊断评测、正式评测均显式传递同一协议；子进程 hello 回传实际协议，父进程不匹配则拒绝运行。

## 固定场景的配对对照

共同条件：FP32 冻结 SmolVLA，trilinear + arm_bias + legacy 相机，gain=.2、arm multiplier=1、保护开启；101–108 是反复查看的诊断采样噪声种子，不是独立场景或未见测试。旧对照取自同日已封存的 base-vs-ppo 实验，另有四回合 fresh legacy 兼容验证。

| 方法 | 保护协议 | 成功 | 掉落 | 超时 | model_limit | 数值异常 |
|---|---|---:|---:|---:|---:|---:|
| 零残差 | legacy | 3 | 0 | 5 | 0 | 0 |
| 固定夹爪 | legacy | 5 | 0 | 3 | 0 | 0 |
| 零残差 | trilinear_v1 | 3 | 1 | 4 | 0 | 0 |
| 固定夹爪 | trilinear_v1 | 5 | 0 | 3 | 0 | 0 |

15/16 回合的 state/control/J/banana_center 逐 tick 完全一致。全部旧成功回合保留。seed107 零残差从超时变为掉落，仍是失败；不能表述为保护适配提升了成功率。
该案例新协议卸载 17 tick，两次完整原始动作回放（含真实 guard 计算）各 2580 tick，command/state/J 误差均为 0，最终完整 MuJoCo 状态逐位一致。

## 原有压缩失败案例复查

只选取旧 PPO 已知触及压缩边界的三个案例，权重和归一化冻结。这是控制器压力回归，不能作为新 PPO 成功率估计，也没有新增学习收益。

| 原检查点／种子 | 旧结局 | 新结局 | 新最小 J（100 Hz） | 卸载 tick |
|---|---|---|---:|---:|
| seed-42 / 107 | model_limit | timeout | 0.537270 | 38 |
| seed-43 / 102 | model_limit | model_limit | 0.481230 | 52 |
| seed-44 / 103 | model_limit | timeout | 0.557535 | 25 |

PPO43/seed102 的剩余失败发生于卸载释放后的一个 tick。额外单步反事实保持前面 1272 tick 和手臂动作不变，分别重放原夹爪指令、仅允许 +.004 的恢复增量、继续开爪 .04，三者仍在该 tick 触及 pad_compression（J 分别约 .48123/.49879/.49965），且保持 healthy。因此不能把失败简单归因于那一次闭合跳变；这也不能排除更早的控制调整有帮助。证据见 release-counterfactual.json，未因此改变候选协议。

![保护动作与物理轨迹](../../../../experiments/reinforcement-learning/runs/20261002-contact-guard-adaptation/guard-diagnostics.png)

J 极值和任务结局由 analyze.py 从完整 100 Hz 物理行重新计算。原评测脚本的 min_active_J 等汇总只采样 20 Hz transition 末状态，本报告没有将其视为全轨迹极值。

## 回归与证据

- 先失败后通过：旧 guard 在 J=.59 的行为回归失败；新协议和配置传递测试由失败变为通过，完整日志在 tests/。
- 94 项 RL 测试、67 项相关物理测试通过。物理套件日志保留了 MuJoCo 病态刚度/惯性警告；本轮闭环没有 physics_error。
- seed1004 在 none/arm_bias 下仍正常 model_limit，仿真保持 healthy；正常成功参考重复两次，各 1350 tick，误差为 0。
- 四回合 legacy 新跑与封存参考逐 tick 一致；新 guard 的 GPU reset 重复、CPU 原始动作回放，以及 guard 关闭时的训练零残差预检均验证一致。
- 正式 evaluate_residual_ppo.py 单回合 smoke 与诊断 stress-43 对照一致；其检查点只是原 seed43 权重的拷贝，配置切到新协议以测试入口，没有训练。
- 所有实际 worker manifest 核对体积协议、重力、相机、保护名、FP32 和 [.5,.5,.5] 终止阈值；物理源码/core 哈希未变，基座 ONNX/norm 哈希重新验证。
- 串行诊断 26 回合总墙钟 1175.10 秒；另有正式入口 1 回合。部分 CPU 回归与 GPU 评测同时运行，耗时只作记录，不作性能提升证据。
- 独立只读审查见 review.md，源码前后副本、完整差异、配置、每个 GPU 启动前检查、模型哈希及逐回合日志均保留。

## 冻结协议及下一步

协议 ID：`trilinear_arm_bias_legacy_camera_guard_v1`。完整定义见 frozen-protocol.json；长训候选配置为 `rl/configs/residual_ppo_81920_trilinear_arm_bias_guard_v1.json`，对应 81,920 transitions。
训练、阶段评测及基线必须使用该同一配置中的环境/控制参数。若更改相机、残差范围、奖励、保护或物理参数，需建立新协议与新基线，不能混称为训练步数收益。
本轮完成的是协议适配与验收，尚未启动长训练。启动前还要落实 8k/16k/32k/64k/80k 的 model + VecNormalize 成对检查点保留和配对评测调度；当前 trainer 的轮转只保留最近 8 个 update，直接长跑会丢失早期学习曲线检查点。
仍保留局限：特权仿真观测；只验证离桌保持而非完整放置；相机训练预处理尚未从服务器核实；50 示范模型的真实抓取能力不能由本轮仿真对照精确归因。2001–2050 保持封存，未操作真实机器人。
