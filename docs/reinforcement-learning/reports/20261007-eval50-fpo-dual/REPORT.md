# 50 回合配对评测与双种子训练结果

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261007-eval50-fpo-dual)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261007-eval50-fpo-dual/REPORT.md)。

评测使用开发噪声seed101–150，固定同一场景、相同初始RGB/state与IID噪声协议。101–108旧开发回归逐动作hash和结局复现；109–150是42个新增开发噪声。以下比例不能解释为实机或跨场景成功率。

| 模型 | success | drop | timeout | model_limit | physics_error | 成功比例 |
|---|---:|---:|---:|---:|---:|---:|
| original | 30 | 1 | 7 | 12 | 0 | 60% |
| bc42 | 27 | 5 | 11 | 7 | 0 | 54% |
| fpo42 | 29 | 3 | 15 | 3 | 0 | 58% |
| fpo43 | 34 | 2 | 5 | 9 | 0 | 68% |
| fpo44 | 37 | 1 | 5 | 7 | 0 | 74% |

| 相对原模型 | 原失败→成功 | 原成功→失败 | 配对成功率差 | 精确McNemar p（探索性） |
|---|---:|---:|---:|---:|
| bc42 | 8 | 11 | -6.0% | 0.647606 |
| fpo42 | 11 | 12 | -2.0% | 1 |
| fpo43 | 11 | 7 | +8.0% | 0.480682 |
| fpo44 | 14 | 7 | +14.0% | 0.189247 |

物理仍为trilinear / arm_bias / legacy / trilinear_v1；J三项0.5，成功3cm/双侧接触/无桌面接触/连续2s，回合30s仿真。没有修改保护、动作执行、场景布局或特权actor观测。已逐回合核对接触/高度成功轨迹，共485379行；全部推理噪声由独立NumPy seed重建核对。

model_limit是原模型工作域的正常终止，与非有限/反转/自适应子步耗尽等physics_error分开。扩大开发噪声样本是在测策略在这一场景的稳定性；不能由此排除50条示范覆盖不足或仿真材料/视觉差异。

BC控制为seed42。FPO42与BC42训练随机流匹配；FPO43/44用于观察FPO训练随机性，缺少对应BC43/44，不能把相对BC42的差异全部归因于RL目标。多项p值未校正，不作为自动扩大长训练或部署门槛。

| 模型 | 加权平均推理ms | 全部回合墙钟s | GPU采样峰MiB |
|---|---:|---:|---:|
| original | 223.25 | 1600.02 | 2572 |
| bc42 | 221.00 | 1744.81 | 2572 |
| fpo42 | 224.73 | 1968.22 | 2572 |
| fpo43 | 220.89 | 1582.46 | 2572 |
| fpo44 | 220.25 | 1604.22 | 2572 |

推理耗时不是固定输入速度benchmark；评测为同步仿真，墙钟变慢不会缩短30s仿真回合。每阶段通过owned清理和退出60s观察，图和逐seed诊断见[分析JSON](../../../../experiments/reinforcement-learning/runs/20261007-eval50-fpo-dual/analysis-final.json)与[对比图](../../../../experiments/reinforcement-learning/runs/20261007-eval50-fpo-dual/comparison-final.png)。

双路资源与训练记录见[继续运行状态](../../../../experiments/reinforcement-learning/runs/20261007-eval50-fpo-dual/continuation-pipeline.json)、[双路资源guard](../../../../experiments/reinforcement-learning/runs/20261007-eval50-fpo-dual/dual-guard/result.json)。若联合驻留试验触及资源预算，将明示串行回退及失败证据，不把回退描述为并发成功。仅seed43/44各100次优化更新，没有8万/16万环境步长训练、没有ONNX替换或实机操作。
