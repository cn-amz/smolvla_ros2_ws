# 训练与评测报告

报告阅读版按日期排列。日志、指标、模型与快照位于 `experiments/`，从每篇报告的“实验目录”链接进入。历史结论按各批次协议理解。

| 批次 | 主要报告 | 补充说明 |
|---|---|---|
| 20261007-training-input-restoration | [训练输入恢复验证](20261007-training-input-restoration/REPORT.md) | — |
| 20261007-fpo-newline-v2 | [恢复输入后的直接 FPO100：完整短训练与配对评测](20261007-fpo-newline-v2/REPORT.md) | [PLAN.md](20261007-fpo-newline-v2/PLAN.md) |
| 20261007-eval50-fpo-dual | [50 回合配对评测与双种子训练结果](20261007-eval50-fpo-dual/REPORT.md) | [PROTOCOL.md](20261007-eval50-fpo-dual/PROTOCOL.md) |
| 20261007-bc-matched-seeds | [同种子BC/FPO控制补齐结果](20261007-bc-matched-seeds/REPORT.md) | [PROTOCOL.md](20261007-bc-matched-seeds/PROTOCOL.md) |
| 20261006-server-dataset-comparison | [本地转换数据与服务器原训练数据核对（2026-10-06）](20261006-server-dataset-comparison/REPORT.md) | — |
| 20261006-lerobot-conversion | [pick_banana 原始数据转换审计（2026-10-06）](20261006-lerobot-conversion/README.md) | — |
| 20261006-direct-finetune-v1 | [SmolVLA直接微调短试验结果](20261006-direct-finetune-v1/REPORT.md) | — |
| 20261003-training-monitor | [自动监控、分析与最多两个种子复现](20261003-training-monitor/README.md) | [aggregate.md](20261003-training-monitor/aggregate.md) · [analysis-seed42.md](20261003-training-monitor/analysis-seed42.md) |
| 20261002-ppo-81920-preparation | [81,920 步 PPO 训练准备（2026-10-02）](20261002-ppo-81920-preparation/README.md) | — |
| 20261002-base-vs-ppo | [原模型与残差PPO：成功率对照及强化学习经验](20261002-base-vs-ppo/README.md) | — |
| 20261001-model-environment-attribution | [2026-10-01：模型接近能力与环境控制的归因](20261001-model-environment-attribution/README.md) | — |
| 20261001-demonstration-audit | [原始50条示范与模型输入契约审计](20261001-demonstration-audit/README.md) | — |
| 20260930-arm-residual-range | [手臂残差范围候选（2026-09-30）](20260930-arm-residual-range/README.md) | — |
| rl-optimization-20260926 | [强化学习效果、仿真合理性与控制实时性分析](rl-optimization-20260926/REPORT.md) | [PLAN.md](rl-optimization-20260926/PLAN.md) · [RL_DESIGN.md](rl-optimization-20260926/RL_DESIGN.md) · [VERIFICATION.md](rl-optimization-20260926/VERIFICATION.md) · [control-report.md](rl-optimization-20260926/control-report.md) · [physics-report.md](rl-optimization-20260926/physics-report.md) · [train-seed-report.md](rl-optimization-20260926/train-seed-report.md) |
| 20260926-precision-eval50 | [FP32 / FP16 / 80k PPO 成功率评测](20260926-precision-eval50/README.md) | — |
| 20260926-multiseed-8192 | [多种子残差PPO：3 × 8192步](20260926-multiseed-8192/README.md) | — |
| rl-eval50-paired-20260924 | [原模型与强化模型：50 次配对评测](rl-eval50-paired-20260924/README.md) | — |
| rl-logging-review-20260923 | [本地训练指标复核（2026-09-23）](rl-logging-review-20260923/README.md) | — |
| rl-8192-three-seeds-20260923 | [三种子训练：8192 steps × 3](rl-8192-three-seeds-20260923/README.md) | — |
| rl-80000-seed42-repaired-20260923 | [修复后80,000步，种子42](rl-80000-seed42-repaired-20260923/README.md) | — |
| rl-80000-seed42-20260923 | [种子42：80,000步训练](rl-80000-seed42-20260923/README.md) | — |
| rl-contact-stability-20260922 | [非零残差接触稳定性：实验范围与判据](rl-contact-stability-20260922/DESIGN.md) | — |

[返回分类导航](../README.md) · [实验数据索引](../EVIDENCE_INDEX.md)
