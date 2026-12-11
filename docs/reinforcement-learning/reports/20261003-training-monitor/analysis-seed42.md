# seed42：81,920 步训练自动分析

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261003-training-monitor)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261003-training-monitor/analysis-seed42.md)。

分析时间：2026-10-03T01:53:58.540140+08:00

| 方法 / 步数 | success | drop | timeout | model_limit | physics_error |
|---|---:|---:|---:|---:|---:|
| zero | 3 | 1 | 4 | 0 | 0 |
| fixed_grip | 5 | 0 | 3 | 0 | 0 |
| ppo:8192 | 3 | 0 | 5 | 0 | 0 |
| ppo:16384 | 3 | 1 | 3 | 1 | 0 |
| ppo:32768 | 3 | 0 | 5 | 0 | 0 |
| ppo:65536 | 0 | 1 | 4 | 3 | 0 |
| ppo:81920 | 3 | 1 | 3 | 1 | 0 |

最终模型相对 zero：救回 [105]；丢失 [104]。
最终模型相对 fixed_grip：救回 []；丢失 [104, 107]。

续跑门槛：未达到：最终模型未优于 zero；最终模型低于 fixed_grip；最终模型丢失原模型已成功种子；最终模型增加 model_limit

## 训练回合分布（不等于评测成功率）

- 0–8192 步：15 回合，{'timeout': 12, 'success': 2, 'model_limit': 1}
- 8192–32768 步：48 回合，{'timeout': 35, 'drop': 1, 'model_limit': 5, 'success': 7}
- 32768–65536 步：67 回合，{'model_limit': 13, 'timeout': 44, 'success': 9, 'drop': 1}
- 65536–81920 步：35 回合，{'timeout': 20, 'success': 4, 'model_limit': 10, 'drop': 1}

## 解释边界

同一固定场景、8 个重复诊断噪声种子；每个回合对应 12.5 个百分点，不是独立场景泛化或显著性结论。门槛固定使用最终模型，不能改用最好的中途检查点。

原模型与固定残差共同失败的种子可能涉及视觉/基座能力或环境差异，单凭这组成功率不能确定因果。physics_error 单独视为数值故障，model_limit 是触及物理有效性边界；训练 loss 不能单独证明策略收敛。

基座模型冻结，PPO 使用特权状态；因此任何增益属于本协议下残差控制的增益。2001–2050 留出集未使用。
