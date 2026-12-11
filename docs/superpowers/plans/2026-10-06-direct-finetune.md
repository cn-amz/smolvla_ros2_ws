# 本机直接微调执行计划

Spec: `docs/superpowers/specs/2026-10-06-direct-finetune-design.md`

用户已授权执行。无可用Git工作树，不更改仓库元信息；新增banana_finetune包、独立脚本及新证据目录，源码快照与SHA隔离。沿用原GPU外部guard，GPU任务串行。

- [x] 1. TDD实现CFM mask、FPO proxy/clip、变长决策折扣、LOO优势、demo输入与训练权重加载约束。
- [x] 2. 实现PyTorch-only物理IPC rollout及训练runner，旧固定噪声重复101/105；同后端重复与原轨迹/结局比对。
- [x] 3. batch1/accum4真实AdamW100步BC，记录总GPU/allocator/optimizer/grad内存、有限梯度、冻结VLM不变、可训练参数改变，保存新权重。
- [x] 4. 固定新IID决策噪声协议，冻结原网络101–108 baseline及301–316 on-policy训练轨迹；绑定物理与源SHA。
- [x] 5. 100步FPO+BC，缓存旧CFM，同MC重用；与BC-only预算匹配，不驻留第二模型。先红后绿测试防ratio符号、padding、reward terminal优先级错误。
- [x] 6. BC与RL各101–108同协议配对评测，自动汇总图/报告，扩大训练门槛不通过即停止。
- [x] 7. 必要原测试、完整新回归、fresh-context独立最终审查、报告/交接/哈希清单。
