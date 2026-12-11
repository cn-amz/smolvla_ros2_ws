# 单环境残差 PPO（仿真、特权状态、提起保持）

实验日志和模型输出统一放到 `experiments/reinforcement-learning/runs/`；报告阅读版见[训练与评测导航](../docs/reinforcement-learning/README.md)。

本目录使用独立 `.venv-rl` CPU learner；冻结的 15000 SmolVLA 由既有 `smolvla_ur5e` 进程使用 TRT FP32 推理，柔性体由既有 patched `.venv-mujoco313` 子进程运行。不会更新基础权重或连接真机。

## 2026-09-26：多种子训练与独立验证

新增显式配置 `configs/residual_ppo_8192_multiseed_contact_guard.json`：训练基座噪声seed 0–15，验证101–108，预留最终测试2001–2050，8192步。原默认配置继续seed0；新配置尚未完成GPU训练验收，不是已验证的成功率提升。每回合记录实际seed，显式reset seed不消耗随机池序列。训练/验证/最终集必须互斥，物理场景仍固定。

```bash
.venv-rl/bin/python scripts/train_residual_ppo.py \
  --config rl/configs/residual_ppo_8192_multiseed_contact_guard.json \
  --output experiments/reinforcement-learning/runs/rl-multiseed-new-run
```

须在具备GPU的项目主机运行，输出目录不得已存在；继续使用既有基座数值自检和物理保护。预检固定seed0，之后才启用池；验证显式逐seed reset、冻结归一化。不同源码协议应新建实验，旧批次不能直接 `--resume` 混入新数据。

评测现在报告有效回合Wilson 95%区间、成功/尝试数、有效完成比例及完整配对差异；错误仍单列。详见 [当前证据与改动](../docs/reinforcement-learning/reports/rl-optimization-20260926/REPORT.md)、[下一阶段方案](../docs/reinforcement-learning/reports/rl-optimization-20260926/RL_DESIGN.md)、[测试方法与结果](../docs/reinforcement-learning/reports/rl-optimization-20260926/VERIFICATION.md)。下文固定seed描述及早期验收保留作旧默认配置/历史记录。

## 运行

安装仅作用于 learner：`bash scripts/setup_residual_rl.sh`。

```bash
.venv-rl/bin/python -m unittest discover -s rl/tests -p 'test_*.py'
.venv-mujoco313/bin/python -m unittest discover -s scripts/rl_probe -p 'test_*.py'
.venv-rl/bin/python -u scripts/train_residual_ppo.py --output experiments/reinforcement-learning/runs/rl-training-new-run
```

输出目录必须不存在。默认配置 `rl/configs/residual_ppo_15000_contact_guard.json`，2048 transitions；这是管线验证，不是收敛预算。脚本执行 SB3 check_env、30 秒零残差基线复现、固定 +0.01 闭合度试探（原始 gain=1 配置为 +0.05）、训练、checkpoint/归一化重载、两个确定性评估回合。只有一个 GPU 模型实例，评估串行复用。

## 契约

- 20 Hz RL；每步 5×10 ms 物理推进，基础动作仍按 50 Hz 模型点时间轴在 100 Hz 下发。每 0.5 秒仿真时间重推理，推理时物理暂停，RTC delay=0。
- 动作为 7 维 [-1,1] 残差；原始尺度六关节各 0.02 rad、闭合度 0.10；默认 contact_guard 配置乘 residual_gain=0.2，实际为 ±0.004 rad / ±0.02。每 10 ms 残差变化最多为满幅的 1/5。最终关节范围和夹爪 [0,1] 限制保留。可选 contact_guard 在10ms下发前限制总夹爪闭合目标以卸载严重压缩的软垫，会修改基础动作；零残差等价性仅在关闭它时成立。阈值见下方说明。
- 74 维观测：q/实际闭合度、qdot、香蕉相对指垫中点位置（世界坐标）、香蕉几何中心速度、最低点离桌、双侧接触力幅值、接触/桌面标志、未来 5 个基础目标、上次执行残差、回合/推理相位、保持计时、香蕉/左垫/右垫最小体积比以及接触控制器激活状态。旧70维checkpoint不兼容。属于仿真特权策略，不能直接当真机策略。
- reset 清空 RTC/残差/任务状态并丢弃渲染预热帧。当前固定布局，基础 diffusion seed=0；learner seed=42。不是独立随机场景训练。
- 连续 ≥30 mm 离桌、无桌面接触、双指接触维持 200 个 10 ms tick 成功；成功在当前 50 ms transition 末返回 terminated。掉落指曾连续离桌 0.2 s 后重新接触桌面且尚未成功，终止回合。该首版不检测所有空中失夹/落地模式；禁止将其称完整任务判据。
- 30 秒为 truncated，可 bootstrap；成功/已定义的掉落为 terminated。物理异常直接中止训练并保留快照，不制造健康转移继续学习。
- 势函数 `-min(relative_distance/0.3,1)+2*clip(clearance/0.03,0,1)`；奖励为 `gamma*Phi(next)-Phi(prev)`，真实终止的 next Phi=0，加首次成功 +10、掉落 -5、残差幅度与变化各 -0.01×均方。奖励不归一化。力/应变及非任务碰撞的惩罚尚未标定和加入；不用于完整放置任务。

## 产物

`result.json` 保存检查、训练和评估状态；`updates.jsonl` 保存每批 PPO 更新及 learner RSS；`resources.jsonl` 和 `resource_summary.json` 保存分阶段资源。采样约 0.5 秒，短 PPO update 可能没有独立 GPU 采样点，不能把缺失当零占用。

`ppo_final.zip` 包含 SB3 policy/value/optimizer；`vecnormalize.pkl` 保存观测统计。评估冻结统计、关闭 reward normalization。重新加载后从新回合开始，不是物理中途精确续训。

`environment/physics/` 保存每 10 ms 状态与接触；`environment/policy/` 保存基础模型图像及 normalized/raw chunk，均为磁盘诊断，RGB 不进入 PPO buffer。失败文件与既有数值保护的 snapshot 一并保留。

仅当零残差复现、有限数值更新、保存重载、资源检查都通过，才继续考虑扩大预算；是否提升抓取要另做对照评估。

## 2026-09-22 初次验收（接触控制器加入前，历史记录）

CPU learner 依赖安装、SB3 check_env、零残差 30 秒轨迹复现通过。固定 +0.01 闭合度一次试验通过提起保持；+0.05 在约8.2秒触发物理保护。conservative 配置实际采集927个完整训练 transition，完成一批512样本的有限值 PPO 更新，随后第二回合约27.4秒再次触发自适应子步上限。**2048步、机器人策略保存重载与最终评估尚未通过；不要把当前配置当已验证可长训练配置。**

当前应先排查已保存的柔性体失败快照，不继续盲目增加训练步数。所有物理保护保留，没有把错误转移送入 PPO。

训练日志曾因保留字段 `info['episode']` 被整数占用而失败，现已修复为 `episode_id` 并接入 SB3 Monitor。

已补充每次健康更新后的成对 checkpoint：`update_N.zip`、`update_N_vecnormalize.pkl`，两者写完后原子更新 `checkpoint_latest.json`。新增保存重载逻辑通过 CPU Pendulum 单元测试；它不是机器人任务训练结果。最后失败运行的 `latest_pre_update.zip` 是第一批更新前的初始策略（n_updates=0），不能当已训练模型使用；本轮没有保留下已更新的机器人策略。

## 接触稳定性控制器（2026-09-22）

`rl/configs/residual_ppo_15000_contact_guard.json` 启用实验性变形反馈夹爪控制器。触发条件为 `min_pad_J<0.05` 或 `banana_J<0.60 且 min_pad_J<0.35`；当 `min_pad_J>0.10 且 banana_J>0.70` 时解除。激活后夹爪闭合目标上限为 `actual + clip(0.5*(min_pad_J-0.07), -0.04, -0.01)`。只限制继续闭合，不阻止张开；可覆盖基础模型目标，不能把它称为纯残差限幅。使用仿真特权变形信息，不直接适用于真机。原材料和物理保护不变。

每10ms物理日志记录 `flex_min_volume_ratios`、`contact_guard`、raw/command/applied控制；实际执行残差包含控制器覆盖。奖励未改变，没有额外“稳定性成功”奖励。

复现实验：

```bash
.venv-rl/bin/python scripts/probe_residual_contact.py --output experiments/reinforcement-learning/runs/contact-probe-new
.venv-rl/bin/python scripts/train_residual_ppo.py --config rl/configs/residual_ppo_15000_contact_guard.json --output experiments/reinforcement-learning/runs/contact-train-new
```

训练预检先关闭控制器验证原零残差轨迹，再按配置开启固定残差预检与训练。运行结果与局限见 `docs/RL_CONTACT_STABILITY_REPORT_20260922.md`。

最终验收：组合变形控制器在保守幅度内完成2048步、4批PPO更新（SB3累计n_updates=9），保存重载动作差0；两个固定场景重复评估均在18.45s成功。大残差+0.05仍失败，不能扩大幅度或宣称长训练/泛化已验证。详见上述接触稳定性报告。默认训练配置已改为contact_guard；`BananaResidualEnv`底层默认关闭控制器以兼容基线，训练入口明确按配置启用。
