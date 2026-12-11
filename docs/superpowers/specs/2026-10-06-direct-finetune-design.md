# SmolVLA 本机直接网络微调试验

用户已授权按建议执行，特别要求先验证本机8GiB显存是否足够。原checkpoint与旧证据只读；不操作真实机器人。此次是短训练能力/资源/效果试验，不宣称100步收敛。

## 固定约束与比较

物理沿用trilinear/arm_bias/legacy/trilinear_v1、J=.5，finite/fold/inversion/substep保护全部保留。lift/hold成功判据与30秒回合不改。原PyTorch适配器、原归一化、语言/RGB/state/chunk/RTC不改。2001–2050封存。

先用旧固定episode噪声协议重复101、105，对比封存PyTorch轨迹，检验同后端重复性。新RL协议v1每次2Hz决策独立采样50x32高斯噪声；这是on-policy条件分布需要，旧的整回合复用噪声不能直接视为每步独立随机策略。冻结原模型/BC/RL的正式短对照统一用新协议、配对101–108；训练种子301–316，与评测分离，仍是固定场景的噪声变化。

## 资源与训练

单个完整FP32原模型驻留，冻结VLM；微调原99880992个动作专家/state/action/time projection参数。AdamW lr1e-6、betas(.9,.95)、weight_decay1e-10、grad norm1；microbatch1，梯度累积4；BC先100次optimizer updates。真实测量optimizer两阶状态、梯度、激活及CUDA上下文总显存。PyTorch allocator预算5120MiB，外部总占用采样预算6144MiB，RAM4GiB/磁盘12GiB预留，power/control=on；退出观察60秒。预算不是GPU全局硬上限。超额/非有限/Xid立即停止自有任务，保留失败，不reset GPU。

若全专家不满足资源门槛，停止该阶段，再降低累积/使用LoRA单独版本验证，不自动增大预算。禁止同时驻留reference/VLA副本；old CFM scalar缓存CPU。checkpoint只存可训练张量与优化器/RNG，严格绑定原checkpoint SHA，加载时逐键/形状严格校验，原VLM不变。

BC用现有50条59980帧真实演示，LeRobot pyav只读加载，7维原norm、50帧chunk、episode边界padding屏蔽、dummy相机遮罩同原适配器。它们是原训练集，不是独立验证集。

## RL短试验

采用McAllister等FPO的exp(old_CFM-new_CFM) PPO-clip代理，称FPO适配试验，不称精确likelihood PPO。用新采样协议采16条原网络on-policy轨迹、每决策完整50x32归一化chunk和旧RTC leftover。旧/新CFM用同一独立MC时间uniform(0,1)、高斯噪声，K=1；训练velocity包含与部署相同的RTC修正。full chunk包括会影响后续RTC的tail，按全50x32元素平均的CFM作代理，temperature=1、clip=.2。

奖励沿原LiftTask potential与成功+10/drop-5/model_limit-5，零残差的magnitude/smoothness为0，不另调奖励。20Hz奖励累积到2Hz决策，gamma=.99按实际transition次数折扣。episode结束MC return-to-go，按其他轨迹同决策索引的leave-one-out均值作baseline，全批advantage标准差归一化，无critic。actor只RGB、机器人state，RTC为采样器历史；特权物理量只用于奖励/终止，无特权critic。

从同一原网络起点作100个FPO+BC optimizer updates，与100步BC-only控制相同训练预算。每个microbatch一条on-policy sample与一条demo，lambda_BC=1；每轮使用固定旧CFM/MC样本，记录ratio、clipping、梯度/BC/actor损失和真实更新次数。非有限停止，代理log-ratio极值/动作漂移单独报告。短试验不承担完整训练结论。

## 完成与扩大门槛

3组各101–108配对结果与显存/时间/数值保护/清理完整记录，报告success/drop/timeout/model_limit/physics_error。若RL成功数量高于原网络、model_limit与physics_error不增加、资源通过，才考虑下一轮；8回合不能证明泛化或真机提升。无改进就保留负结论，不自动扩大或追加种子。
