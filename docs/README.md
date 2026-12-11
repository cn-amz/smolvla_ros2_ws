# 项目文档导航

**快速查找：[问题解决索引](../问题解决索引.md)** · [文档与日志存放规则](DOCUMENTATION_LAYOUT.md)

说明文档和报告阅读版放在 `docs/`；训练日志、模型检查点、评测轨迹、指标、图像及快照放在项目根目录 `experiments/`。

| 文档分类 | 内容与入口 |
|---|---|
| [使用指南](guides/README.md) | 架构、操作流程、香蕉与接触说明 |
| [工程修复](engineering/README.md) | 输入、执行器、物理、GPU 故障；[报告列表](engineering/reports/README.md) |
| [强化学习](reinforcement-learning/README.md) | 训练与评测结论；[报告列表](reinforcement-learning/reports/README.md) |
| [交接记录](handoffs/README.md) | 按日期接续工作，保留当时语境 |
| [设计与计划](design/README.md) | A800 方案、设计规格和实现计划 |

## 当前结果与下一阶段

- [2026-10-07 BC/FPO 完整对照](reinforcement-learning/reports/20261007-bc-matched-seeds/REPORT.md)：七模型共 350 回合开发噪声评测；固定场景结果不代表实机或跨场景成功率。
- [问题原因、修复和验证索引](../问题解决索引.md)：按现象查找对应报告。
- [完整实验交接](handoffs/HANDOVER_20261007_BC_MATCHED_COMPLETE.md)：本机补齐与封存结果。
- [A800 训练方案](design/A800_TRAINING_20261007.md)：首版迁移、多轮训练和评测设计；方案不代表已实施。

## 查找原始数据

[实验数据总入口](../experiments/README.md) · [RL 实验数据索引](reinforcement-learning/EVIDENCE_INDEX.md) · [工程验证数据索引](engineering/EVIDENCE_INDEX.md)

历史实验正文保留在原始记录中，便于核验；日常阅读使用本页的分类报告。旧 `docs/...` 实验路径仅作为兼容链接，日志实体已移到 `experiments/`。
