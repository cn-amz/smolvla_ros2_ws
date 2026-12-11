# 原 PyTorch checkpoint 与部署 ONNX 验证计划

> **For agentic workers:** Execute inline with `superpowers:executing-plans`; perform one final independent review. User has explicitly authorized completing this verification.

**Goal:** 完成原网络严格加载、输入/RTC 对齐、可求导检查及短闭环回归，形成可复核的通过或失败结论。

**Architecture:** 新增独立 PyTorch 输入适配器和验证入口，复用原物理子进程及动作调度。使用原 checkpoint 和本机冻结 ONNX，模型与仿真 GPU 操作串行；全部输出在新的验证证据目录。

**Tech Stack:** 当前 LeRobot / PyTorch FP32、ONNXRuntime CUDA/TRT FP32、MuJoCo 3.13、原 safetensors 与 processor。

**Spec:** `docs/reinforcement-learning/HANDOVER_20261006_SERVER_ALIGNMENT.md` 与 `evidence/20261006-server-dataset-comparison/training-input-contract.json`。

## Global Constraints

- 不操作真实机器人、不改旧模型或封存实验、不启动 RL/BC 训练。
- trilinear + arm_bias + legacy camera + trilinear_v1 guard；所有物理 J<0.5 终止、fold/inversion/finite/substep 保护和 lift/hold 成功定义不变。
- GPU 串行，运行前确认无其他计算任务；不杀无关任务。
- 仅诊断噪声种子 101–108 与现有 seed1004 回归条件，最终种子 2001–2050 不使用。
- 网络加载必须严格核对全部参数；使用原 processor stats，保留一个空相机 mask；同噪声、同 RTC leftover/mask、同 Euler 时间步比较。

## Review Focus

- 未加载或错误架构的 tensor 不得以非严格加载放行。
- 输入从 uint8 RGB 到 [0,1] 及相机顺序不得与部署版不同。
- RTC 第一次无 leftover 和随后有 leftover 的行为均须测试，不得只比较无 RTC。
- 小 FP32 差异可在反馈中放大，离线差异与闭环结局必须分开报告，不要求虚假的逐位相同。
- 所有子进程清理必须验证实际拥有的进程；数值异常不得标成正常 model_limit。

## Tasks

- [x] 读取原 checkpoint 权重及必要 VLM 配置/tokenizer 到本地独立目录，保存来源与 SHA；服务器只读。
- [x] 创建 `rl/banana_direct/pytorch_policy.py`，实现输入适配、严格 FP32 加载、前缀编码和与部署一致的 RTC Euler 采样；先写 `rl/tests/test_direct_policy_contract.py` 失败测试，再实现。
- [x] 创建 `scripts/verify_direct_checkpoint.py`，对部署 reference、真实数据样本与保留的仿真观测比较 prefix、逐步 denoise、normalized/raw chunk 和执行前缀；无 leftover、有 leftover、原配置/更正配置均覆盖。记录误差、阈值、耗时、显存及实际 provider。
- [x] 验证原动作专家和 state projection 的梯度有限且非零，不更新原权重；记录冻结/可训练参数数量。
- [x] 离线比较通过后，创建 `scripts/verify_direct_closed_loop.py`，通过原 `rl_baseline.py` 物理 IPC，比较原 ONNX 与 PyTorch 的诊断短闭环；保存全部图像、chunk、物理轨迹和 success/drop/timeout/model_limit/physics_error。先通过小范围回归，再扩展 101–108。完整执行结果：两版均3/8成功，39次同输入shadow通过，3组结局不同，原严格paired gate失败，负结论保留。
- [x] 运行适配器相关测试和必要的原物理/调度回归；完成独立审查，保存 REPORT、manifest 和交接。没有通过的检查明确保留失败结论，不以开始训练代替验证。32项CPU恢复回归、原12项物理/seed1004回归及结果独立复算完成，最终strict gate失败证据保留。

当前 workspace 无 Git 元信息；使用新文件、新模型目录及证据快照隔离，不创建无关仓库或覆盖已有文件。

## GPU 故障后的 Task 5 执行修订

用户已确认恢复任务是本验证。2026-10-06 pilot 退出约46.5秒后出现GSP Xid120/154；新证据和旧源快照独立保存在 `evidence/20261006-checkpoint-validation-recovery`。不将它称作已证实的显存OOM，不将显存预算声称为GSP问题已解决。

- TRT 和 PyTorch 分进程串行，必选单一 phase；TRT阶段只声明phase_complete。PyTorch阶段利用TRT保存的PNG/state/noise/RTC进行同输入shadow，然后按原完整配对gate判定；单阶段不能构成全部通过。
- 模型适配器、offline脚本、归一化、调度、物理源码和全部阈值不改；offline-final的身份已重新核对有效。跨阶段核对原源/模型SHA、MuJoCo库与物理配置、每对reset状态、完整TRT图像与数值artifact哈希。
- 资源预算：PyTorch allocator2560MiB、CUDA arena每session1024MiB、TRT workspace512MiB；总显存采样6144MiB、RAM预留4096MiB、磁盘12GiB。它们不是跨库全局硬上限；进程外monitor超额时只停止所拥有new-session进程组。
- 在本次恢复实验期间要求GPU PCI power/control=on，用户需要在终端通过sudo设置；暂不改BIOS、Xorg或驱动。等待设置时只做CPU工作。
- 每阶段结束后观察60秒（覆盖历史故障延迟），记录GPU总占用、系统内存、当前boot Xid、进程退出/清理。若仍出现Xid，保留失败证据并停止后续GPU阶段，不执行自动reset。
- 恢复修复有先红后绿测试；独立审查指出的种子JSON类型、后代/probe清理、失败路径退出观察、跨阶段资源guard绑定已修正。退出观察和清理等待的中断会记录后继续执行，独立session的已退出physics后代也回收并验证无残留，当前32项CPU测试通过（20 direct+12资源）。复审后冻结执行源，再运行TRT 101–108和PyTorch 101–108；最后统一生成报告和交接。

## 完整GPU执行结果

用户完成临时power/control=on后，TRT与PyTorch串行16回合、39次shadow及每阶段60秒退出观察已完成，GPU Xid0、数值异常0、无自有进程残留。GPU峰值2368/2572MiB，原模型/物理/适配器源码未变。完整严格paired gate失败，只5/8结局一致；按Goal交付可复核负结论，不改gate或物理阈值凑通过。

结果报告：`docs/reinforcement-learning/evidence/20261006-checkpoint-validation-recovery/REPORT.md`；交接：`docs/reinforcement-learning/HANDOVER_20261006_CHECKPOINT_VERIFICATION_RESULT.md`。Task6在最终证据核对与结果独立审查后完成；完整验证为可复核负结论，尚未启动新训练。
