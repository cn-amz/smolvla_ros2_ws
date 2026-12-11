# 交接：接触保护适配与协议冻结（2026-10-02）

用户要求：先适配并跑短闭环，保持物理终止阈值不变，再固定训练/评测协议。已完成；没有启动 PPO 训练。

## 实现与冻结结果

证据：`evidence/20261002-contact-guard-adaptation/README.md`。协议定义 `frozen-protocol.json`，完整配置 `rl/configs/residual_ppo_81920_trilinear_arm_bias_guard_v1.json`。

- 新增 `contact_guard_protocol=trilinear_v1`：要求 trilinear；香蕉/两指垫最小 J<.60 激活，全部 J>.70 释放，100 Hz；只卸载夹爪。默认 legacy 原样保留。
- 训练入口、诊断评测、正式评测和子进程协议校验均接入；物理 J<.5、fold/inversion/非有限状态等检查、重力、相机、残差范围、奖励和成功条件均未改。
- 冻结：trilinear + arm_bias + legacy camera、FP32、gain .2、arm multiplier 1、600 步/30s 上限；只验证 lift/hold，未验证放置。
- 94 项 RL 测试、67 项相关物理测试通过；红→绿证据齐全；seed1004 保持正常 model_limit，正常成功参考与 reset/回放保持逐位一致。

## 新结果

基线 101–108：zero **3 success / 1 drop / 4 timeout / 0 model_limit / 0 physics_error**；fixed_grip **5/0/3/0/0**。旧基线为 zero 3/0/5/0/0、fixed 5/0/3/0/0。全部成功保留，15/16 数值轨迹逐 tick 不变；seed107 zero 从超时变为掉落，不能算成功率提升。

旧 PPO 压缩案例：42/107 与 44/103 从 model_limit 变为 timeout；43/102 仍是正常 pad_compression，已提前卸载 52 tick。对 43/102 的末个释放 tick 做三种夹爪指令反事实（原指令、+ .004 恢复、继续开 .04），都仍 model_limit；不能只归因于该次闭合跳变，也不能据此否定更早的控制调整。未因此修改候选阈值。

26 个串行 GPU 诊断回合耗时 1175.10s，加正式评测入口 1 回合；没有数值异常。旧协议 fresh 4 回合逐 tick 复现；新 guard GPU reset 两次与 CPU 原始动作+guard 回放两次一致。正式入口与诊断入口的同案例轨迹完全相同。8 个实际 worker manifest、物理源码/模型哈希已核查，GPU worker 已退出。

## 下一步边界

- 用户此前讨论 8 万/16 万步，当前已准备 81,920 步候选配置，但本轮授权具体任务是适配、回归和冻结，没有新训练。
- 启动长训练前落实 8192/16384/32768/65536/81920 的 policy+VecNormalize 成对检查点保留、阶段配对评测与断点处理。当前 save_bundle 默认只保留最近 8 个 update；直接跑 80k 会丢失早期检查点。
- 下一轮 PPO 应在此同一协议下新训，保持动作范围/奖励等不变以检验训练预算。零残差与固定夹爪基线使用本轮对应协议；旧 PPO 是迁移诊断，不是新协议训练结果。
- 101–108 已反复用于诊断；2001–2050 仍封存，不得调参使用；训练种子只改变基座采样噪声，不是不同随机场景。
- 相机训练预处理服务器核对仍未解决。保留 legacy 是本轮已验收协议选择，不代表视觉域已对齐。
- 遵守原交接第3节：不动实机、不弱化物理/成功保护、不覆盖旧证据、GPU 串行、不杀无关进程。
- 本证据目录完成 manifest 封存后不得修改；后续实验新建目录。
