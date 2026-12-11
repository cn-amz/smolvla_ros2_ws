# BC43/44 配对控制补充协议

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261007-bc-matched-seeds/PROTOCOL.md)。

用户在2026-10-07要求补齐上一轮缺少的同种子BC控制，并讨论A800进一步训练。已确认的范围：BC seed43、44各100次optimizer更新，随后每模型50个配对开发噪声回合101–150；采用上一轮原模型、BC42、FPO42/43/44的封存结果，不重写或重新训练它们。

训练直接使用原生产trainer，不修改算法、数据、checkpoint、语言、归一化、RTC或物理终止。FP32、micro1/accum4、AdamW lr1e-6、冻结VLM、有效步BC权重；从原checkpoint重新初始化optimizer。两个BC任务串行，每任务沿用6144MiB全卡采样预算、原5120MiB allocator；每阶段使用已修复child登记窗口的guard派生副本，idle/no-Xid/资源/owned清理与完整60秒退出观察全部通过才进入下一阶段。没有GPU reset、不改桌面/驱动/电源、不杀无关进程、不连接实机。2001–2050继续封存；没有自动长训练。

复用源码复制到此新目录并记录来源SHA。旧实验20261007-eval50-fpo-dual的manifest必须为8fcf4b99fabf2d4dd0fc8696fa2c550aefcd26fe4f53b3687ececf68a914e56b；采用前及封存前重新核验旧证据、关联输入和源码。所有报告只写本目录。

分析核验7模型同一物理/语言/场景，50回合完整配对、初始RGB/state、IID噪声、overlay、接触/高度判据和源码。BC与FPO分别按seed42/43/44配对，示范400次抽样的次序必须一致；新增43/44还比较保存的Torch/CUDA/demo RNG终态。MC缓存与在线抽样是FPO特有项，不要求其与BC相等。条件统计不当作跨场景或实机成功率。

实现步骤：1. 已审guard/helper/rollout副本和来源记录；2. 采用seal及匹配训练控制的失败回归→实现→CPU验证；3. 独立复核入口/分析/封存边界；4. 两次BC训练；5. 两次50回合评测；6. 完整分析、图表和封存。启动后的文件冻结，若发生失败保留证据且停止，不在原目录无声续跑。

A800准备和讨论放在单独20261007-a800-preparation目录，避免在本轮封存过程中写入额外文件。此协议不包含新多轮训练器或服务器长训练的启动。
