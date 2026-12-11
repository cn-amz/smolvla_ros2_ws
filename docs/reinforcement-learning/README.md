# 强化学习训练与评测

这里保存方案说明和报告阅读版。实际训练日志、检查点、评测轨迹和指标存放在[RL 实验目录](../../experiments/reinforcement-learning/runs/)；按批次查找见[实验数据索引](EVIDENCE_INDEX.md)。

## 最新完整结果

2026-10-07 完成原模型、BC42/43/44、FPO42/43/44 各 50 回合配对开发评测，共 350 回合。

| 模型 | 原模型 | seed42 | seed43 | seed44 | 三训练种子均值 |
|---|---|---|---|---|---|
| 原模型 | 60% | — | — | — | — |
| BC | — | 54% | 44% | 72% | 56.7% |
| FPO＋BC | — | 58% | 68% | 74% | 66.7% |

[完整对照报告](reports/20261007-bc-matched-seeds/REPORT.md) · [对比图](../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds/comparison-final.png) · [完成交接](../handoffs/HANDOVER_20261007_BC_MATCHED_COMPLETE.md)

每个微调模型仅 100 次 optimizer 更新。FPO 相对匹配 BC 的收益为 +4/+24/+2 个百分点，主要集中 seed43；没有据此证明收敛或稳定泛化。全部回合没有 physics_error，正常 model_limit 单列。固定场景、开发噪声种子 101–150 不是独立随机场景或实机评测。

## 下一阶段设计

[A800 多轮训练方案](../design/A800_TRAINING_20261007.md)：先迁移回归，再用更新后的策略逐轮采集新回合，保留匹配 BC 与多种子对照。方案撰写时尚未实施服务器多轮训练器；具体卡号仍需落实，最终测试种子 2001–2050 保持封存。

## 阅读报告

- [全部训练与评测报告](reports/README.md)：按日期查看短 FPO、BC 对照、PPO 与数据核对记录。
- [训练输入修复](../engineering/TRAINING_INPUT_FIX_20261007.md)：语言换行与 BC 权重合同。
- [2026-10-07 新语言协议下 FPO](reports/20261007-fpo-newline-v2/REPORT.md)。
- [2026-09-26 三方向优化](reports/rl-optimization-20260926/REPORT.md) · [当时的 RL 设计](reports/rl-optimization-20260926/RL_DESIGN.md)。
- [本机 RL 基础设计](RL_LOCAL_DESIGN_15000_20260921.md) · [资源测量](RL_15000_RESOURCE_REPORT_20260922.md) · [训练环境](RL_TRAINING_ENV_REPORT_20260922.md)。

历史报告的状态只适用于当时批次与协议；不同物理、语言或后端条件的成功率不能直接混合。
