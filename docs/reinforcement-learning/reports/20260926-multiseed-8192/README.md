# 多种子残差PPO：3 × 8192步

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20260926-multiseed-8192)；[原始正文](../../../../experiments/reinforcement-learning/runs/20260926-multiseed-8192/README.md)。

2026-09-27已完成全部三次训练。旧评测结束后，于北京时间00:32:10开始训练，01:24:12完成训练和验证，耗时约52分钟，总采样24,576步。状态见 [batch_status.json](../../../../experiments/reinforcement-learning/runs/20260926-multiseed-8192/batch_status.json)，核验汇总及模型哈希见 [completion-summary.json](../../../../experiments/reinforcement-learning/runs/20260926-multiseed-8192/completion-summary.json)，调度日志见 [batch.log](../../../../experiments/reinforcement-learning/runs/20260926-multiseed-8192/batch.log)。

## 完成结果

| learner seed | 实际步数 | 训练完整回合成功/总数 | 独立验证成功 | 验证压缩越界 | 验证掉落 | 验证超时 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 8192 | 5/39 | 0/8 | 6 | 1 | 1 |
| 43 | 8192 | 8/40 | 0/8 | 7 | 1 | 0 |
| 44 | 8192 | 6/39 | 0/8 | 6 | 0 | 2 |

三个模型共享同一组8个验证噪声种子，24次执行不能当24个独立场景样本。19次验证失败为pad_compression，通常发生于仿真约7.28–9.52秒；其余2次掉落、3次超时。没有验证成功，当前不能宣称新方案具有泛化提升，也不能按不同seed集合与旧模型直接比较胜负。

训练期间118个完整回合中94个model_limit（79.7%），19次成功（16.1%），1次掉落、4次超时；排除预检和训练后验证，不包含最后未结束的训练回合。实际训练基座噪声覆盖分别14/16、13/16、16/16，说明有放回抽样在短训练下并不保证每个seed覆盖。

三个模型均完成16轮rollout更新，吞吐约10.87–11.07 transitions/s；环境检查、零残差基线、checkpoint重载动作一致性（差0）及验证归一化冻结均通过；未发现本批次物理异常快照。训练完成证明链路可运行，不等于策略有效。

本轮未扩大到32k/80k，也未使用封存的2001–2050。下一步应先在相同101–108条件比较零残差与固定夹爪残差，并复盘压缩越界时的接触/动作，判断基座本身失败与残差造成失败的比例；在解决主要接触有效域阻塞后，再决定课程与训练预算。

## 固定实验配置

- learner seeds依次42、43、44，各从头训练8192步，单GPU模型实例，串行执行。
- 训练基座噪声seed池0–15；每次训练结束，逐个验证101–108。
- 最终测试2001–2050封存，不在此批次使用；场景及物理参数不随机化。
- FP32冻结SmolVLA基座，74维特权观测、残差gain .2、原接触保护、γ=.99、λ=.95保持不变。
- 每次先进行基座数值自检、SB3环境检查、固定seed0零残差基线对照、固定夹爪残差预检。
- 真实物理数值异常停止当前训练和后续种子，保留日志/快照；不自动重试或伪造健康transition。
- 启动各seed前检查源码哈希；排队期间若源码变化则明确停止，需要建立新实验。

配置：[42](../../../../experiments/reinforcement-learning/runs/20260926-multiseed-8192/config-seed-42.json)、[43](../../../../experiments/reinforcement-learning/runs/20260926-multiseed-8192/config-seed-43.json)、[44](../../../../experiments/reinforcement-learning/runs/20260926-multiseed-8192/config-seed-44.json)。运行后各 `seed-N/` 保存result、updates、成对checkpoint、归一化和资源记录，`seed-N.log`为控制台日志。默认检查点保留最近8套及final，历史基座/旧PPO模型不覆盖。

## 时间与状态

训练时间估算约45分钟，加上三次启动、预检和24个验证回合；实际以日志为准。队列等待时间另计，已有精度评测仍有剩余案例，不能把调度进程启动写成训练已开始。

`waiting_for_existing_evaluation` 表示排队；`running` 的runs条目给出当前训练PID和最近PPO更新；`completed`仅当三个seed均完成且各result为completed。任何失败状态均须查看错误后处理，不支持静默跳过。

脚本：[run_batch.py](../../../../experiments/reinforcement-learning/runs/20260926-multiseed-8192/run_batch.py)。没有对现有评测发送暂停或终止信号。若改变优先顺序，应先协调现有批次，避免两个任务争用GPU。
