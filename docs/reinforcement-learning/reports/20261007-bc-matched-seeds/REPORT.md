# 同种子BC/FPO控制补齐结果

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds/REPORT.md)。

原模型与BC42/FPO42/43/44采用已封存50回合结果；新增BC43、44各100次更新和50回合配对评测。场景固定，开发噪声101–150；不解释为实机、完整搬运放置或跨场景成功率。

| 模型 | success | drop | timeout | model_limit | physics_error | 成功比例 |
|---|---:|---:|---:|---:|---:|---:|
| original | 30 | 1 | 7 | 12 | 0 | 60% |
| bc42 | 27 | 5 | 11 | 7 | 0 | 54% |
| fpo42 | 29 | 3 | 15 | 3 | 0 | 58% |
| bc43 | 22 | 2 | 11 | 15 | 0 | 44% |
| fpo43 | 34 | 2 | 5 | 9 | 0 | 68% |
| bc44 | 36 | 3 | 2 | 9 | 0 | 72% |
| fpo44 | 37 | 1 | 5 | 7 | 0 | 74% |

| 训练seed：FPO相对同seed BC | BC失败→FPO成功 | BC成功→FPO失败 | 成功率差 | 配对精确McNemar p |
|---|---:|---:|---:|---:|
| 42 | 9 | 7 | +4.0% | 0.803619 |
| 43 | 16 | 4 | +24.0% | 0.0118179 |
| 44 | 9 | 8 | +2.0% | 1 |

三训练种子平均成功比例：BC 56.7%，FPO+BC 66.7%，差 +10.0%。训练随机性单位为3；没有把重复的开发噪声种子当作150个独立场景。配对p值为探索性、多重比较未校正。

三个seed均核验100次更新、400次示范抽样的次序/有效步/权重、学习率等算法配置，以及保存的Torch、CUDA和demo RNG终态；FPO特有的online RNG不要求与BC相等。VLM冻结、动作专家确实更新、原输入身份不变。

物理阈值J=.5、抬升3cm/双侧接触/无桌面接触/保持2s、30s仿真及所有保护不变。model_limit与physics_error分别统计。逐回合核验初始RGB/state、IID噪声、接触/高度轨迹，共670279行；所有GPU阶段完成owned清理和60秒退出观察。

[七模型对比图](../../../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds/comparison-final.png) · [完整分析与流匹配](../../../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds/analysis-final.json) · [补充流程](../../../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds/pipeline.json)

A800准备在独立目录进行，本轮没有启动服务器长训练。
