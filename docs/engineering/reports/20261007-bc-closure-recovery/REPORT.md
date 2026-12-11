# BC 对照实验封存恢复（2026-10-07）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261007-bc-closure-recovery)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261007-bc-closure-recovery/REPORT.md)。

结论：训练、评测和分析均已完成；中断发生在最后的 CPU 封存核验。恢复仅运行原已审封存入口，2026-10-07 20:47:34 北京时间正常退出，退出码0。最终清单及关键实档重新核对通过，未重跑 GPU 训练或回合。

## 中断位置与可确认原因

原 pipeline 在20:09:36记录 complete，两个新BC模型各100次更新、各50回合评测完整；七模型分析和对比图已存在。四个新GPU guard均passed，完成至少60秒退出观察。原launcher/supervisor已不存在，也没有残留封存进程；原finalization日志为0字节，closure-verification、completion-summary及completion-manifest尚未产生。因此丢失的是封存进程，不是已完成的模型和评测数据。

机器启动时间仍为2026-10-06 19:58:14；20:00之后内核OOM/Xid查询未返回记录。退出信号和触发者没有保留下来，不能断言由OOM、GPU错误、重启或关闭某个界面导致，也不能把它归因于模型训练失败。

## 恢复方式与验证

确认旧进程退出、四个guard通过、训练/评测完整及冻结源码不变后，使用用户级临时服务 `smolvla-bc-seal-20261007-recovery.service` 执行原 `seal_controls.py`，其父进程为用户进程管理器。CUDA_VISIBLE_DEVICES为空，禁止Python bytecode写入，日志写在本恢复目录，避免在实验封存后添加日志。原训练与评测入口没有再次启动，物理阈值和输入未更改。

核验覆盖：

- 旧完整实验31367个文件、相关输入/源码，以及更早B/F封存证据的fresh rehash。
- 祖先清单：direct-finetune-v1共7174文件、training-input-audit共26文件、training-input-restoration共4319文件；已直接核验的祖先不重复认定为新的实验。
- 本次12099文件的完整集合、大小和全部SHA；原封存入口在写清单后再次逐文件复核。
- 恢复后额外核对完整集合/大小，重算18个关键文件SHA，包括两份新trainable权重、报告、图、训练/评测结果及四个guard，冻结源码与旧完整实验manifest身份仍一致。
- 独立从七个result重新统计350回合结局，重新计算三组精确McNemar p值；核对全部350组初始reset state和双路PNG哈希。

本轮实验清单SHA256：`e7a1782164c2fa396ed17a56b60e0fa82b1a23fd4e68ed13a6e4e496324050c0`，12099文件，3352905980字节。封存后不向 `20261007-bc-matched-seeds` 继续写文件。

## 完整结果与解释

每模型50回合，开发噪声101–150，固定场景，物理/语言/归一化/RTC不变。所有模型physics_error为0。

| 模型 | success | drop | timeout | model_limit | physics_error |
|---|---:|---:|---:|---:|---:|
| original | 30 | 1 | 7 | 12 | 0 |
| BC42 | 27 | 5 | 11 | 7 | 0 |
| FPO42 | 29 | 3 | 15 | 3 | 0 |
| BC43 | 22 | 2 | 11 | 15 | 0 |
| FPO43 | 34 | 2 | 5 | 9 | 0 |
| BC44 | 36 | 3 | 2 | 9 | 0 |
| FPO44 | 37 | 1 | 5 | 7 | 0 |

三个训练seed平均：BC56.7%，FPO+BC66.7%，相对匹配BC+10个百分点，相对原模型60%为+6.7个百分点。同seed差值分别+4、+24、+2个百分点；对应配对精确p为.803619、.0118179、1，属探索性比较、未作多重比较校正。

seed44的BC本身已有72%，FPO为74%，因此不能将FPO44相对原模型的14个百分点全部归因于RL。当前改善主要集中seed43，不能仅取最好seed，也不能将重复的50个开发噪声当作150个独立场景。结果不证明收敛或跨场景/实机成功率；训练随机性单位仅3。

成功仍为底部离桌3cm、双侧接触、无桌面接触、连续2s，30s仿真上限，J阈值三项均.5及所有必要保护不变。model_limit是正常模型工作域终止，与非有限/反转/自适应子步耗尽等physics_error分开。2001–2050最终测试种子未使用，没有真实机器人操作或服务器长训练。

[完整实验报告](../../../reinforcement-learning/reports/20261007-bc-matched-seeds/REPORT.md) · [七模型图](../../../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds/comparison-final.png) · [最终封存清单](../../../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds/completion-manifest.json) · [独立重算](../../../../experiments/reinforcement-learning/runs/20261007-bc-closure-recovery/independent-results-recheck.json) · [恢复最终核验](../../../../experiments/reinforcement-learning/runs/20261007-bc-closure-recovery/final-verification.json) · [封存日志](../../../../experiments/reinforcement-learning/runs/20261007-bc-closure-recovery/seal.log)
