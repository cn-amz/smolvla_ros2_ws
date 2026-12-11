# 81,920 步 PPO 训练准备（2026-10-02）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261002-ppo-81920-preparation)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261002-ppo-81920-preparation/README.md)。

用户已授权准备完成后启动。第一轮为 seed42，基座 SmolVLA 冻结；环境、保护、奖励、残差范围和 PPO 超参数沿用已冻结协议。训练和最终评测为仿真，不操作真实机器人。

## 已完成准备

- 99 项 RL 测试通过，见 tests/rl-suite-final-verified.log；有红→绿记录。环境/控制/评测源码（除新增训练持久化逻辑）与冻结协议哈希一致，基座模型和完整配置一致。
- --keep-all-checkpoints 保留每 512 步更新后的全部策略/优化器、对应 VecNormalize、独立 SHA 清单；成对文件与目录项先持久化，再原子发布 latest。
- 永久 training_episodes.jsonl 记录每个训练回合的结局、步数、return、base seed；高频诊断日志继续有界轮转。正在进行的回合不会被伪装成已完成样本。
- 中断恢复：新输出目录 --resume-from 指向旧 training 目录，校验配置/源码/Torch/检查点哈希，恢复策略、优化器、归一化和累计计数，剩余预算正确。从新回合开始，不声称保存物理状态或 RNG 逐位延续。
- 评测恢复：--evaluate-from 指向已达目标步数的 training 目录，仅在新输出目录打包评测，不重训。
- 可捕获的停止信号走明确拥有子进程的清理，CPU 真实父子进程测试通过；不使用宽泛进程组清理。SIGKILL 无法捕获，不能保证即时收净全部后代。

## 训练与评测顺序

第一轮连续训练 81,920 transitions（160×512）。训练中不插入会改变当前环境或 RNG 的评测；全部检查点保留。完成后自动串行评测 8192、16384、32768、65536、81920 五个阶段及 zero、fixed_grip，共 7×8=56 回合；训练器本身另有末尾8回合校验。

所有方法使用101–108同一组诊断噪声种子。2001–2050封存，不用于调参。输出 learning-curve.json/csv，分别统计 success/drop/timeout/model_limit/physics_error 和相对 zero 的救回/丢失。

自动流水线 scripts/run_residual_learning_curve.py；实际启动命令/PID见 launch.json。进程使用独立会话，标准输入断开，日志写入文件，不依赖本次工具调用继续存活。

## 进度与恢复

活动实验目录：../20261002-ppo-81920-seed42/。

- 最新学习进度：training/result.json 的 actual_timesteps，以及 training/checkpoint_latest.json。
- 当前实际阶段：training/phase.txt；外层 status.json 是整段任务的状态。
- 日志：training.log；训练回合摘要 training/training_episodes.jsonl；更新指标 training/updates.jsonl。
- 训练结束后：evaluation/episodes.jsonl、learning-curve.json/csv。

恢复时务必用新输出目录；不得改旧模型或证据。若未完成训练，向同一个 launcher 传 --resume-from <旧training目录>；若检查点已达81920，只需重跑评测则用 --evaluate-from <旧training目录>。先检查GPU，不与其他任务争用；不要用 --resume-from 重跑已达预算的训练。

本目录记录准备证据，活动日志可能继续写入，因此尚未对整个目录做最终封存。源文件修改前副本、源码快照、changes.diff 和哈希均已保存。不是训练完成或成功率提升报告。
