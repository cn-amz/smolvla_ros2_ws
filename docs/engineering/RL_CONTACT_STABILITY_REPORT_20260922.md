# 非零残差接触稳定性实验（2026-09-22）

当前结果：已实现可选的变形反馈夹爪控制器，保留原成功抓取轨迹，并完成保守残差范围的3个随机种子回合；原较大+0.05闭合残差仍触发物理保护，不能声称全范围稳定。**保守幅度内已完成2048步PPO、保存重载及两次确定性评估，全程无物理异常。**

## 根因证据与修改范围

两份旧失败快照都显示软指垫局部四面体单元接近零体积，触发自适应子步上限。这里的J是**单个单元当前体积/静止体积的最小值**，不代表整块指垫或整个香蕉缩至该比例。

原PPO失败动作序列从reset重放，state最大差0并复现原故障。仅在失败快照单步减小闭合目标，可以通过该10ms；这不足以证明闭环稳定。基础模型的新画面会改变后续机械臂动作，闭环验证必须单独做。

新增[ContactGuard](../../rl/banana_residual/contact_guard.py)，仅在训练物理IPC下发路径可选启用，每10ms读变形量后限制总夹爪目标。**可以覆盖基础模型闭合目标，不是单纯缩小残差**。实际指令、控制器干预与变形量全部记录。

最终实验候选：

- `min_pad_J < 0.05`，或 `banana_J < 0.60 且 min_pad_J < 0.35` 时激活。
- `min_pad_J > 0.10 且 banana_J > 0.70` 时解除。
- 激活时闭合目标上限：`actual + clip(0.5*(min_pad_J-0.07), -0.04, -0.01)`；允许请求更大张开，机械臂目标不变。
- 观测70→74维，增加三个最小J和控制器激活状态。执行残差观测包含控制器覆盖。旧70维checkpoint不兼容。
- 奖励、材料、软体积分、反转保护、自适应深度、基础模型和RTC均未更改。源哈希核验见[protected-source-hashes.json](../rl-contact-stability-20260922/protected-source-hashes.json)。

这些阈值是当前模型上的实验值，不是通用材料安全阈值；需要仿真特权信息，不能直接部署真机。

## 三个候选的实际结果

| 候选 | 数值稳定性 | 抓取能力 |
|---|---|---|
| 提早卸载：pad J<0.35 | 零残差、+0.05、3个随机种子都完成30s | 抑制原本成功的+0.01抓取；主动停止短训，无PPO更新 |
| 晚卸载：pad J<0.05 | 原故障点重放通过，但闭环约8.21s又失败 | 未继续扩大此版本验证 |
| 组合条件：指垫极限压缩，或香蕉与指垫同时受压 | 两条旧失败重放及额外2s末目标保持通过；保守随机回合通过；+0.05闭环约8.42s仍失败 | 原+0.01在19.1s成功，轨迹完全保留；随机3回合2成功1掉落 |

没有因为重放通过就宣称闭环修复。第二、第三候选新失败快照也精确重现：
[晚触发失败重放](../rl-contact-stability-20260922/late-failure-replay.json)、[组合条件失败重放](../rl-contact-stability-20260922/combined-failure-replay.json)。最后大残差失败前，执行的夹爪目标已经低于实际闭合度，指垫仍局部退化；仅靠夹爪卸载无法覆盖这种接触/机械臂耦合，未继续叠加阈值。

## 保守范围验证

保守残差尺度：六关节各±0.004rad、夹爪闭合度±0.02。随机指令为七维独立高斯N(0,0.22313)，裁剪[-1,1]，种子42/43/44。基础模型noise seed=0、同一固定场景；不是独立随机场景，也不是已训练PPO。

| 回合 | 步数 | 结果 | 夹爪干预10ms tick数 | transition/s |
|---|---:|---|---:|---:|
| 固定+0.01闭合 | 382 | 提起保持成功 | 0 | 9.33 |
| 随机seed42 | 361 | 抬高后掉落，正常任务终止 | 0 | 9.63 |
| 随机seed43 | 374 | 提起保持成功 | 23 | 9.57 |
| 随机seed44 | 375 | 提起保持成功 | 0 | 9.51 |

原+0.01成功轨迹与新版本1910条物理记录逐项比较：state、applied_ctrl、banana_center最大差均0，见[成功轨迹对照](../rl-contact-stability-20260922/success-trajectory-equivalence.json)。三个随机回合没有物理异常，不证明所有探索动作或长训练都稳定。

[汇总数据](../rl-contact-stability-20260922/combined-bounded-results.json)、[曲线](../rl-contact-stability-20260922/combined-bounded-comparison.png)。

保守随机试验整卡GPU采样峰值2683MiB，测试进程RSS合计峰值8837.4MiB；固定候选试验整卡峰值2688MiB。GPU包含桌面/渲染，RSS可能重复计共享页。初版试验曾与物理接口测试短暂重叠，整卡峰值3254MiB，原始值保留，不作为模型单实例占用。每0.5秒采样可能漏掉瞬态。

## 最终2048步训练验收

| 检查 | 实测结果 |
|---|---|
| SB3 check_env、关闭控制器的30s基线 | 通过；state/ctrl/banana差均0 |
| 固定+0.01预检 | 19.1s提起保持成功 |
| 完整训练 | 2048 transitions，4批更新；SB3累计n_updates=9，部分epoch因KL提前停止 |
| 训练墙钟与速度 | 218.17s，9.39 transition/s（含更新/保存开销） |
| 更新耗时 | 每批约0.010–0.031s，CPU learner |
| 更新checkpoint | 512/1024/1536/2048四组策略+归一化参数齐全，全部SHA256核验通过 |
| 重载 | optimizer state 13项；保存前后确定性动作最大差0 |
| 重载后评估 | 两次均369步（18.45s）成功，回报10.8041，动作哈希相同；归一化统计冻结 |
| 物理异常 | 0；没有异常snapshot；训练期间干预60个10ms tick |
| 最终单元/接口测试 | 17项learner测试、5项物理接口测试通过；pip check通过 |

评估是同一布局、同一噪声的确定性重复，**不是两个独立测试场景，不是泛化成功率**。固定+0.01和部分随机残差在训练前就能成功，因此也不能将两次评估成功完全归因于学习。此轮证明的是保守范围下的短训练、稳定性与保存重载链路。

训练运行整卡显存采样峰值 **2708MiB（2.64GiB）**；测试进程RSS合计峰值 **8554.2MiB（8.35GiB）**。资源统计含启动、预检、训练与评估，采样间隔0.5s；短更新可能无独立GPU样本，不视为0占用。

[完整结果](../rl-contact-stability-20260922/ppo-2048-combined/result.json)、[审计摘要](../rl-contact-stability-20260922/ppo-2048-combined/audit.json)、[更新日志](../rl-contact-stability-20260922/ppo-2048-combined/updates.jsonl)、[资源原始记录](../rl-contact-stability-20260922/ppo-2048-combined/resources.jsonl)。

可交付的短训模型：[ppo_final.zip](../rl-contact-stability-20260922/ppo-2048-combined/ppo_final.zip)，必须配合其[vecnormalize.pkl](../rl-contact-stability-20260922/ppo-2048-combined/vecnormalize.pkl)和本次74维观测/控制器定义使用。它不是完整放置任务或真机策略。

当前适合继续保守幅度、多种子的小批实验；不直接提高残差到原幅度或启动长训。较大扰动仍需进一步检查机械臂与夹爪协同约束、接触几何/软垫大变形数值行为。

## 可复现入口与证据

- [控制器配置](../../rl/configs/residual_ppo_15000_contact_guard.json)、[使用说明](../../rl/README.md)。训练入口默认已切到contact_guard配置；旧conservative配置与底层环境默认仍关闭，供基线对照。此次实测以显式`--config`运行，完成后只调整了CLI默认配置路径。
- [闭环探针](../../scripts/probe_residual_contact.py)支持`--cases fixed_conservative,random_42,random_43,random_44`，使用新输出目录。
- [三候选设计与证据](../rl-contact-stability-20260922/DESIGN.md)。
- [最终源码快照](../rl-contact-stability-20260922/combined-source)。
- [组合条件固定回合与大残差失败](../rl-contact-stability-20260922/closed-loop-combined)。
- [保守随机回合](../rl-contact-stability-20260922/bounded-random-combined)。
- 所有试验目录保留resources.jsonl/resource_summary.json、10ms物理轨迹、50ms奖励分项、基础模型图像/动作块；失败目录保留NPZ快照。无真机动作。
