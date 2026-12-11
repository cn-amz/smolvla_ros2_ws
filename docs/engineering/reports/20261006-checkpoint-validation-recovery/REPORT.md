# 原 checkpoint 验证结果（2026-10-06）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/REPORT.md)。

验证工作已完成，**严格闭环一致性结论为失败**。原checkpoint严格加载、离线数值对齐、可求导检查和TRT同输入shadow均通过；16个闭环回合完整执行，但有3组配对结局不同。不能把“总成功率相同”写成“全部验证通过”。本任务没有训练或更新原参数。

## 实测结果

| 方法 | success | drop | timeout | model_limit | physics_error | 成功比例 | 回合墙钟合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原ONNX/TRT | 3 | 1 | 4 | 0 | 0 | 3/8（37.5%） | 272.9 s |
| 原PyTorch checkpoint | 3 | 0 | 4 | 1 | 0 | 3/8（37.5%） | 305.8 s |

| 配对噪声种子 | TRT | PyTorch |
|---|---|---|
| 101 | timeout | timeout |
| 102 | success | model_limit: pad_compression |
| 103 | success | success |
| 104 | success | success |
| 105 | timeout | success |
| 106 | timeout | timeout |
| 107 | drop | timeout |
| 108 | timeout | timeout |

结局一致5/8。TRT的8个结局与历史81920实验的零残差基线逐种子相同，但动作SHA不相同，未宣称逐tick相同。两版单次推理加权均值约117 ms/262 ms；时间按同步仿真时钟计，推理速度差异不改变30秒任务时限。

证据：[TRT回合](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/trt/result.json)、[PyTorch回合](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/pytorch/result.json)、[完整严格gate](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/pytorch/paired-result.json)、[派生分析](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/analysis.json)。两个单阶段均为`phase_complete`，完整gate为`failed`；单阶段完成不能代替完整gate。

## 网络与输入验证

- 原checkpoint严格加载450,046,176参数，无缺失或多余键，可训练参数99,880,992。SHA256 `9815c3a75369ad6f23ef608d8c77a917b86ccb49832a30fc75d12e907e4dd04d`。
- [offline-final](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation/offline-final/alignment.json)：32组完整raw/RTC接口比较通过，raw最大绝对误差9.536743e-7。这个离线对照使用`CUDAExecutionProvider/use_tf32=0`，须与部署TRT闭环对照区分。
- [梯度检查](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation/offline-final/gradient-check.json)：动作专家、state projection、action projection梯度均有限且非零；冻结VLM无梯度；optimizer step未执行。
- [身份复核](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/offline-identity-recheck.json)与两个GPU阶段前后SHA检查一致，原模型、输入适配器、预处理/归一化、部署runtime、ONNX、LeRobot代码与版本未变。
- 在保留的TRT图像/state/noise/RTC输入上完成**39次**PyTorch shadow，最大raw动作误差**0.000948697≤固定0.002**，全部通过。此数值是7维动作的最大误差，六个关节用rad、夹爪用归一化开合量，不能解释成统一的空间距离。

## 差异定位：小后端误差进入闭环后被放大

实测：8组初始state、noise、两路PNG均逐位相同。第一段chunk最大误差0.000351548–0.000491381。随后live rollout的状态和图像发生分叉，同输入shadow仍保持在原容差内。

例如seed102：初始chunk差0.000491381；0.5秒时state最大差0.000135899、wrist图像平均像素差0.0579/255，下一chunk差0.002779；之后live chunk差最高0.495514（量纲混合），关节状态差最高0.110416 rad。它与同输入shadow约1e-4至1e-3的差异不是同一项测量，live两条轨迹的输入已不同。

![同输入对照与反馈差异](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/feedback-drift.png)

灰线只用于判断橙色同输入shadow；蓝线比较已经分叉的两条live轨迹。完整数据：[feedback-drift.csv](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/feedback-drift.csv)，可复算脚本：[analyze_verification.py](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/analyze_verification.py)与[plot_feedback.py](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/plot_feedback.py)。数值分析使用`.venv-dataset`，图使用包含Matplotlib的`.venv-rl`；不加载模型、不调用GPU。

seed102在PyTorch回合10.703秒因指垫trilinear J最低0.492754低于0.5正常终止；TRT该种子的指垫最低J约0.857581/0.880167。PyTorch该回合有26个guard介入tick，未记录到直接指垫-桌面接触力；这个指标不能排除其他接触造成的间接压缩。所有数值保护及J阈值保持不变，`model_limit`单独统计，不记成成功或`physics_error`。

推断：这些观测支持后端小数值差异经视觉/动作反馈与软体接触过程放大，而非明显的权重漏加载、相机顺序或归一化错误。[TRT provider](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/trt/providers.json)的FP16关闭、CUDA fallback `use_tf32=1`；没有逐层精度profile，不能把TF32单独认定为唯一原因，也没有证明接触材料与实机一致。

37.5%与用户实机估计30–40%处于相近范围，但这里只有固定场景8个噪声种子，不是独立场景测试，不足以证明仿真实机一致或将所有失败归因于50条轨迹的模型能力。此次验证明确了适配可用与反馈敏感性两个不同结论。

## GPU恢复实测

用户完成临时PCI `power/control=on` 后，两模型分进程串行执行。2026-10-06北京时间：TRT监控21:30:21–21:38:08；PyTorch监控21:38:33–21:45:45。

| 阶段 | 总显存采样峰值 | 最低可用RAM | 退出观察 | Xid | 进程/后代残留 |
|---|---:|---:|---:|---:|---:|
| TRT | 2368 MiB（2.31 GiB） | 11165 MiB | 60.0001 s | 0 | 0 |
| PyTorch | 2572 MiB（2.51 GiB） | 15733 MiB | 60.0001 s | 0 | 0 |

全程未超过6144MiB采样预算，磁盘最低仍约90.53GiB。两物理子进程exit0，末次显存15MiB，无计算PID，临时`on`设置仍保留。采样预算、Torch allocator2560MiB、CUDA arena每session1024MiB、TRT workspace512MiB不是跨库全局硬上限。

[TRT资源监控](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/trt-resources/result.json)为`passed`；[PyTorch资源监控](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/pytorch-resources/result.json)为`failed`，原因明确是worker在严格paired gate失败后exit1。资源探测、60秒退出观察和进程清理自身没有错误，没有把失败包装为通过。日志：[TRT](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/trt-resources/worker.log)、[PyTorch](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/pytorch-resources/worker.log)。

本次条件下未再现此前退出约46.5秒后的GSP Xid120/154。没有证明GPU故障永久修复，也没有证明旧故障是显存OOM；旧故障缺总显存峰值。详见[事故报告](../20261006-gpu-incident/REPORT.md)。未执行GPU reset、驱动/BIOS/Xorg变更或杀其他任务。

## 回归、审查与边界

恢复入口修复了单模型分阶段执行、JSON种子类型、退出后代/中断probe回收、失败路径60秒真实观察、跨阶段guard PID/参数/哈希绑定；清理中断继续有界TERM/KILL，独立physics session的已退出后代也回收。源快照和SHA为`recovery-source-snapshot`及`recovery-cpu-manifest-v2.json`。

[资源回归12项](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/resources-final-green.log)和[direct回归20项](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/direct-final-green.log)通过；各修复的先红后绿日志保留。[入口独立复审](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/independent-review.md)与[结果独立复算](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/independent-result-review.md)无剩余Critical/Important。原[物理回归12项](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation/physics-regression.log)、[seed1004](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation/seed1004-regression.json)通过；物理源码与部署模型在本次前后均未修改。最终再次核对195个源码/模型文件共2,616,079,489字节SHA、两个阶段全部case artifacts及TRT guard绑定，均一致，见[最终检查](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/final-verification-checks.json)。22:00北京时间结束状态见[资源检查](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/final-resource-check.json)，实验清单见[completion-manifest.json](../../../../experiments/reinforcement-learning/runs/20261006-checkpoint-validation-recovery/completion-manifest.json)。

保持trilinear + arm_bias + legacy + trilinear_v1 guard、J=0.5、所有fold/finite/inversion/substep保护、20Hz同步调度及600步/30秒不变。成功仍是底部离桌≥3cm、双侧接触、不碰桌、连续保持2秒，任务是lift/hold，不是完整pick/place。封存种子2001–2050未使用，未操作真实机器人，原始数据/旧模型/旧证据未覆盖。

后续直接网络微调应以本次PyTorch运行时重建自己的冻结baseline及配对评测，不把旧TRT单次成功轨迹当成逐种子必然重现。严格closed-loop替代条件尚未满足；本次完成的是带明确失败结论的验证审计，不自动启动新训练。
