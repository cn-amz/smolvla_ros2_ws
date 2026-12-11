# 训练输入恢复与短回归（2026-10-07）

用户明确要求“请你先改回进行验证”。本轮完成尾部BC有效时间步加权恢复，以及原训练语言换行的零更新对照/短BC回归；没有新RL、长训练、ONNX导出或实机操作。

报告：[REPORT.md](evidence/20261007-training-input-restoration/REPORT.md)。图：[validation-comparison.png](evidence/20261007-training-input-restoration/validation-comparison.png)。原始结果、权重、guard、一次性诊断脚本及独立复核均在该新目录；此前两轮封存证据/相关文档保持原版本。

| 101–108，IID决策噪声，固定场景 | 成功 | 超时 | 掉落 | 材料边界 | 数值异常 |
|---|---:|---:|---:|---:|---:|
| 原checkpoint旧10-token条件 | 1 | 3 | 1 | 3 | 0 |
| 原checkpoint恢复换行11-token，零参数更新 | 7 | 1 | 0 | 0 | 0 |
| 旧BC，100步 | 0 | 8 | 0 | 0 | 0 |
| 只修尾部BC，100步，仍旧语言 | 0 | 8 | 0 | 0 | 0 |
| 两项恢复BC，100步，训练/评测同换行 | 7 | 1 | 0 | 0 | 0 |

语言单项新增6成功、丢失0；两项恢复BC相对换行原checkpoint新增/丢失均0。语言输入适配是本固定协议低成功率的重要原因，不能把提升归为RL参数优化或实机泛化改善。两种换行模型均105超时：已形成连续双侧接触，但底部最大离桌19.83/24.61mm，达不到原3cm/2秒条件。其余7个噪声种子均成功。2001–2050继续封存未用。

生产修正在 `rl/banana_finetune/objectives.py`、`training.py`、`scripts/direct_finetune_train.py`、`direct_finetune_rollout.py`。BC microbatch按n_i/总n加权，actor仍1/累积数平均；预取4条样本未改变400抽样或末尾Torch/CUDA/demo RNG。[7,50,50,50]权重恢复7/157、50/157、50/157、50/157。尾部单项前三次无padding loss与旧BC精确一致，第4次padding才改变聚合。

新训练默认 `training-newline-v1`；新评测必须显式加 `--language-protocol training-newline-v1`。评测保留 `deployment-v1` 旧默认用于历史复现（本轮101/102动作哈希逐位相同），不要省略协议后比较成绩。overlay元数据/loader与on-policy训练均校验语言，旧缺失字段归旧部署语言；新条件不能使用旧语言301–316采集或旧CFM缓存。原inference adapter/ONNX权重图保持旧身份，本轮变更仅在新微调/验证层。

BC flow time实际为.001+.999×Beta(1.5,1)，online FPO为uniform(0,1)，probe为.5，新配置已准确分开记录。FPO32D/RTC/奖励及未来7D mask议题没有在本轮修改/检验。

三组同8个固定训练分布CFM probe：原10token.102871，原11token.011622；尾部单项100步后.058266，两项恢复100步后.011908。不是独立holdout/收敛证明。冻结350,165,184 VLM参数，训练99,880,992专家/投影参数，FP32、microbatch1、累积4、AdamW lr1e-6；有效汇总仅恢复原每卡batch4目标，不是复现原4卡batch16全过程。

物理模式固定trilinear/arm_bias/legacy wrist camera/trilinear_v1，J阈值三项全.5，原有限值/折叠/翻转/自适应子步保护不变。6GPU阶段串行，allocator5120MiB/外部采样6144MiB，各退出观察60秒；全GPU训练峰值3467MiB（约3.39GiB），全部guard/清理通过、无新Xid。监控不重置GPU、不改系统设置、不杀其他任务。完整RL suite176 passed+61 subtests；原forward有效步汇总代数CPU100组验证通过。

下一步以恢复换行的原checkpoint作为固定基线，重新采集匹配语言的on-policy数据，再做短FPO/BC配对与保真检查。本轮7/8不是RL收益；既有长训练扩展门槛未因此通过，不能自动追加长训练/不同种子。原50条实机轨迹/真实成功率与仿真差异仍需独立评定。

实现/结果独立复核均通过，无Critical/Important；审查复算40条trace、1579条资源样本、实际RNG、155×100 Adam预算及400抽样。收口重hash7442个唯一文件通过，旧7174项+4相关文档、26项+1相关文档保持原seal，198保护输入未变。新证据的最终清单为 `completion-manifest.json`，含所有诊断源码最终身份及本交接文档；独立逐hash封存验证另存/tmp，不回写封存目录。
