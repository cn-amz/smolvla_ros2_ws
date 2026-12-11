# 交接：81,920 步 PPO 已启动（2026-10-02）

用户授权“做训练前准备，准备好后开始训练”。在先前适配、回归和协议冻结的基础上，准备已完成，seed42 的新训练已于 23:30:24（Asia/Shanghai）启动。此记录更新了 HANDOVER_20261002_GUARD.md 中“尚未开始训练”的历史状态；不修改旧封存证据。

## 活动任务

- 独立后台 orchestrator PID：44842。检查 PID 时必须同时核对命令，避免后续 PID 重用。
- 实验目录：`evidence/20261002-ppo-81920-seed42/`。
- 准备、启动命令、日志及验证：`evidence/20261002-ppo-81920-preparation/`。
- 本次只启动 seed42 的 81,920 步，不自动扩展到 seed43/44 或 160k。
- 冻结 SmolVLA，仅训练使用 74 维特权观测的 7 维残差 PPO；不是基座模型微调。

## 已验证

99 项 RL 测试通过；独立代码审查发现的子进程清理、评测恢复、持久化顺序问题已修复并复核。新增全检查点保留、逐回合持久记录、中断恢复和阶段评测流水线，不改变物理、控制、奖励、残差范围或 PPO 超参数。源码副本、差异、哈希、红→绿测试和 review.md 均保留。

启动时 check_env 通过；关闭 governor 的参考预检逐值复现，state/banana_center/applied_ctrl 最大差均为 0。该参考本身以正常 model_limit 结束，不应误报为本次训练数值故障。有界正夹爪预检正常完成 600 步超时，无 model_limit/physics_error。

启动快照时间：2026-10-02T23:36:50.988378+08:00。已完成并提交 3,072 步（6 个采样批次）的检查点。CPU 独立加载验证 policy、优化器、VecNormalize 和计数有效，参数与已观测更新指标均为有限值，配对 SHA 校验通过，源码未发生变化。已完成训练回合 6 个：1 success、5 timeout。这不是评测成功率，不能据此判断改进。

证据：`evidence/20261002-ppo-81920-preparation/startup-verification.json`。

## 协议与自动后续

配置：`rl/configs/residual_ppo_81920_trilinear_arm_bias_guard_v1.json`；完整哈希见活动目录 plan.json。trilinear + arm_bias + legacy camera + trilinear_v1 guard，FP32；物理 J<0.5 终止阈值、fold/inversion/finite 检查和成功条件原样保留。20 Hz 学习、100 Hz 接触保护，600 步/30s 上限；任务是抓取抬起并保持，不是放置。

训练种子 0–15；诊断评测 101–108；最终留出 2001–2050 继续封存。这些是基座采样噪声种子，不是不同随机场景。

每 512 步保存策略、优化器、对应归一化及 SHA 清单，全部保留。连续训练完成后，先执行训练器末尾 8 回合检查，再自动配对评测 8192/16384/32768/65536/81920 五个阶段与 zero、fixed_grip，共 56 回合，输出 learning-curve.json/csv。训练中不插入阶段评测。统计 success/drop/timeout/model_limit/physics_error 和相对 zero 的救回/丢失；不得只看 loss 宣称收敛。

## 读进度与恢复

- `training/result.json`：actual_timesteps 是已完成更新步数。
- `training/checkpoint_latest.json`：最新完整策略/统计对。
- `training/phase.txt`：当前实际阶段；外层 status.json 的 training_preflight 标签覆盖整个训练子进程，不能据此误判仍未训练。
- `training/updates.jsonl`：更新指标；`training/training_episodes.jsonl`：永久逐回合摘要。
- `training.log` 与准备目录 `launcher.log`：子进程和总流水线日志。

入口 `.venv-rl/bin/python -u scripts/run_residual_learning_curve.py --output <全新目录>`。未达预算且旧任务确已停止时，增加 `--resume-from <旧实验/training>`；已达目标但评测中断时，增加 `--evaluate-from <已完成实验/training>`。两者不可并用。先核对 GPU 和拥有的进程，禁止重复启动或杀无关进程。恢复验证配置、源码、Torch 和配对 SHA，恢复优化器及归一化，从新回合开始，不保证物理状态或 RNG 逐位延续。

活动源码在训练和自动评测完成前保持不变：流水线会检查启动时哈希，发生变动则拒绝继续评测。后台任务不依赖本次工具会话，但系统断电后仍需按上述方式恢复，不承诺自动开机续训。

## 保持边界

不操作实机、不弱化物理/成功保护、不改变既有模型或封存证据、GPU 串行。相机训练预处理服务器核对仍未完成；legacy 是已回归并冻结的选择，不代表视觉域已完成对齐。最终效果需等待配对评测；用户提供的实机 30–40% 是估计，不能与仿真少量种子直接做显著性比较。

活动目录仍在写入，未进行最终证据封存。完整训练、阶段评测完成后再核查结果并封存。
