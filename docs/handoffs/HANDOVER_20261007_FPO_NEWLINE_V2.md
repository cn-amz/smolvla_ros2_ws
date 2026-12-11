# 恢复输入后的直接FPO100交接（2026-10-07）

用户授权恢复输入后继续训练，并要求在原超时修复同目录写详细原因/解决报告。已完成新的16条匹配语言采集、FPO+BC100和8种子评测；生产源码沿用上轮封存版本，没有旧证据覆盖、实机动作或ONNX导出。

详细根因：[TRAINING_INPUT_FIX_20261007.md](../engineering/TRAINING_INPUT_FIX_20261007.md)。本轮：[REPORT.md](evidence/20261007-fpo-newline-v2/REPORT.md)、[图](evidence/20261007-fpo-newline-v2/training-comparison.png)、[分析](evidence/20261007-fpo-newline-v2/analysis.json)。旧20260930-timeout-compute-audit仅新增dated入口文件，没有改旧文件；三个此前sealed证据目录保持原集合/身份。

同training-newline-v1、IID决策噪声、固定场景101–108：原checkpoint7success/1timeout；恢复BC100相同；新FPO100为6success/1timeout/1model_limit，无drop/physics_error。105新增成功，102超时和106pad_compression丢失成功，gained1/lost2。outcome_expansion_gate与rl_added_value_gate均false，没有自动扩大或追加种子。

新collect301–316：10success/2timeout/4model_limit，572决策、363正/209负LOO优势。旧无换行rollout/CFM未复用；FPO从同原checkpoint起点、seed42、100optimizer updates，冻结VLM、FP32、micro1accum4、AdamW lr1e-6、lambdaBC1、K1/full50×32/RTC代理。与封存BC的400demo/11padding权重、实际Torch/CUDA/demo RNG相同，155个Adam状态step100；actor专家/state/action_out非零finite梯度、VLM无梯度、初始ratio1。

实际ratio .952547–1.079690，clip_fraction全0；固定训练分布CFM原.01162183、BC.01190847、FPO.01240845；单样本raw动作漂移.00870043。不是holdout/收敛证据。105validlift2.02s/peak73.55mm；102bilateral1.63s/peak10.82mm；106无双侧、leftpadJ=.499914触及原.5工作域，非数值异常。

物理trilinear/arm_bias/legacy/trilinear_v1、J三项.5及所有保护、3cm/2s成功和30s回合不改。actor无对象特权观测、无critic，真值仅原奖励/终止/保护。2001–2050未用，固定场景8开发噪声seed不估计真实成功率。

三GPU阶段串行、均guardpassed/退出观察60秒/owned清理；FPO外部峰3509MiB≈3.43GiB，未见新Xid；无reset/系统修改。原/BC/FPO推理均值223.10/222.07/223.32ms，不能称1ms级加速。pipeline总21.82min，完成于14:09:41+08。当前没有运行中的训练worker。

后续先检验full32代理与物理7D、K1方差、RTC及BC保真等算法选择，明确分阶段、多轮重新采样预算；这些未做本轮消融，不能强行归因。输入修复的1/8→7/8是零更新收益，本轮RL没有增益，不直接扩大为8万/16万或部署新overlay。用户实机30%–40%估计与仿真分布不同，50轨迹覆盖/仿真材料视觉差异仍需独立判断。

本轮独立复核与新旧seal收口记录均在新目录。最终completion-manifest绑定本轮全部实档、诊断源码以及新详细报告/入口/本交接文档；独立最终逐hash验证输出放/tmp，不回写封存目录。以后需要新的试验请新建目录，不在本轮seal中重跑脚本。
