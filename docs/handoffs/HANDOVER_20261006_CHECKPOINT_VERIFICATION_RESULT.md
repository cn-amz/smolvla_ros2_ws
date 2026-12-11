# 原 checkpoint 验证已执行完，严格闭环一致性未通过

用户确认恢复的是checkpoint验证。2026-10-06完成剩余TRT/PyTorch串行GPU验证，未启动训练，未操作机器人。

主报告：`evidence/20261006-checkpoint-validation-recovery/REPORT.md`；机器结果：`analysis.json`、`pytorch/paired-result.json`。新图：`feedback-drift.png`。执行计划：`docs/superpowers/plans/2026-10-06-checkpoint-verification.md`。

## 已确认

- 原checkpoint SHA256 `9815c3a75369ad6f23ef608d8c77a917b86ccb49832a30fc75d12e907e4dd04d`，450046176参数严格加载，无缺失或多余键；99880992可训练参数。
- 原`offline-final`的32组CUDA严格FP32完整raw/RTC对齐通过，raw max9.536743e-7；动作专家/state/action projection梯度有限非零，冻结VLM无梯度，无optimizer step。源/权重身份重新核对并绑定本次两个阶段。
- TRT 101–108：3 success / 1 drop / 4 timeout / 0 model_limit / 0 physics_error。
- PyTorch 101–108：3 success / 0 drop / 4 timeout / 1 model_limit / 0 physics_error。
- 均3/8，但102 success→pad_compression，105 timeout→success，107 drop→timeout，结局只一致5/8。严格paired gate为failed。单阶段result均phase_complete，不能把这个字段误读为整体通过。
- 保留TRT inputs做PyTorch shadow共39次，max raw0.000948697≤固定.002，全部通过。8组t0 state/noise/images逐位相同，t0 chunk差约.00035–.00049；live反馈输入随后分叉。小后端差异经闭环放大是有证据支持的推断，不是TF32唯一原因或仿真材料已标定的证明。
- PyTorch seed102在10.703s pad J=.492754触发原.5模型工作域终止；26 guard ticks，pad-table force0。正常model_limit分开统计；不放宽阈值、不吞异常。
- 全程原source/checkpoint未变，原TRT artifact及TRT guard SHA未变，两个阶段MuJoCo库/配置及每对reset相同。

## GPU恢复

用户已通过sudo临时设置PCI `power/control=on`。TRT和PyTorch只各驻留一个模型，分进程串行；allocator/arena/workspace预算与外部1秒采样6144MiB预算开启。它们不是绝对全局显存硬上限。

总显存采样峰值TRT2368MiB、PyTorch2572MiB；每阶段退出观察60.0001秒，Xid0、资源监控/退出观察异常0；自有worker、独立physics进程及后代全部清理，GPU15MiB无计算PID。临时on仍保留。

TRT resource guard passed；PyTorch resource guard failed是因为strict paired gate抛错导致worker exit1，资源探测/退出监控自身没错误。不能声称两个guard都passed。

此前pilot退出46.5秒后GSP Xid120/154未在本次条件重现，根因仍未最终确认，未自动reset、未改BIOS/Xorg/驱动、未杀无关任务。原GPU事故证据保留。

## 下一步边界

验证审计已完成，不能宣称PyTorch与部署TRT在严格逐种子闭环下可无条件替代。若继续直接网络微调，以PyTorch运行时的冻结原网络重建baseline和同后端配对评测；训练方案尚未执行。不要继续旧残差训练或自动追加seed43/44。

继续遵守`HANDOVER_20260930.md`第3节及后来用户约定：trilinear/arm_bias/legacy/trilinear_v1，J=.5、fold/finite/inversion/substep所有保护不变；lift/hold而非完整place；101–108为固定场景配对噪声种子，2001–2050仍封存；不操作真实机器人、不覆盖旧模型/原始数据/封存证据。

运行入口`verify_direct_closed_loop.py`现在必选`--phase trt|pytorch`；PyTorch必须提供对应`--trt-evidence`与`--trt-resource-evidence`。恢复入口32项CPU回归及独立复审通过，相关源码快照/红绿日志保留。
