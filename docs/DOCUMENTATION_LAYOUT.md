# 文档与实验数据存放规则

整理日期：2026-10-09。阅读说明和保存实验数据使用不同目录。

```text
smolvla_ros2_ws/
├── 问题解决索引.md                 # 常见问题的简洁入口
├── docs/                          # 指南、报告、交接、设计
│   ├── guides/
│   ├── engineering/reports/
│   ├── reinforcement-learning/reports/
│   ├── handoffs/
│   ├── design/
│   └── superpowers/               # 原有设计规格和实现计划
├── experiments/                   # 日志、指标、检查点、轨迹、快照
│   ├── reinforcement-learning/runs/
│   ├── engineering/runs/
│   └── _organization/             # 目录整理的清单和核验记录
├── datasets/                      # 训练数据
├── models/                        # 已有模型与部署包
├── autonomy_runs/                 # 原有自主运行记录
└── log/                           # 原有构建日志
```

## 新实验怎么保存

- 训练或评测输出：`experiments/reinforcement-learning/runs/YYYYMMDD-topic/`。
- 工程诊断输出：`experiments/engineering/runs/YYYYMMDD-topic/`。
- 将 stdout/stderr、CSV/JSONL、TensorBoard/WandB、检查点、图像、轨迹和源码快照保存在同一实验目录，使用不存在的新目录。
- 实验结束后，将结论整理到 `docs/reinforcement-learning/reports/YYYYMMDD-topic/` 或 `docs/engineering/reports/YYYYMMDD-topic/`，链接原始实验数据；报告只保留正文，图片引用实验目录中的文件。
- 交接放在 `docs/handoffs/`，设计放在 `docs/design/` 或原有 `docs/superpowers/`。训练数据和部署包继续使用 `datasets/`、`models/`。

## 历史数据与兼容路径

历史混合目录整体迁移到 `experiments/`，封存原件不拆分、不改写；其中的报告另提供阅读版。旧 `docs/...` 路径保留符号链接，让历史命令和证据引用仍可访问。同一文件没有复制成两套模型或轨迹。

较早的实验在 `experiments/rl-*`、`experiments/softbody-*` 等目录保留原名和层级，以兼容历史脚本；新实验使用上面的分类目录。`docs/` 中的旧实验链接不再作为新输出位置。

本次迁移核对了 103,682 个文件的身份、大小、修改时间及权限，另比对 2,994 个内容哈希和三份主要封存清单。完整记录见[目录整理核验](../experiments/_organization/20261009-docs-split/migration-verification.json)。本次未运行 GPU 训练或评测，未修改模型、物理参数和生产代码。

[返回文档导航](README.md) · [实验数据入口](../experiments/README.md)
