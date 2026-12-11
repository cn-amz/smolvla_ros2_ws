# 交接：原 checkpoint 验证与 GPU 故障

最终更新：用户完成临时power/control=on后，16回合与39次shadow均已跑完。验证审计执行完成，严格闭环一致性失败（5/8结局一致）；本次GPU峰值2572MiB、Xid0、无进程残留。最新结果以 `HANDOVER_20261006_CHECKPOINT_VERIFICATION_RESULT.md` 及 `evidence/20261006-checkpoint-validation-recovery/REPORT.md` 为准；以下保留事故及恢复前记录。

2026-10-06 用户要求先完成验证，随后报告显存异常并询问 Wayland、独显直连与代码上限。当前不要将验证任务标为全部完成。

## 已完成

- 原 checkpoint 已从服务器只读下载到 models/pick_banana_gripper_015000/pretrained_model，SHA256=9815c3a75369ad6f23ef608d8c77a917b86ccb49832a30fc75d12e907e4dd04d。
- 原模型450046176参数严格加载无缺失/多余键。保留双相机与 masked dummy、原 processor、语言 tokens、RTC 和 FP32。适配器 rl/banana_direct/pytorch_policy.py。
- 正式离线证据为 evidence/20261006-checkpoint-validation/offline-final：32组完整 raw 接口最大误差9.5367e-7，有限非零梯度、冻结 VLM 无梯度、无 optimizer step。默认CUDA TF32失败证据保留，不混作实际TRT已验证。
- 15项direct测试、12项物理回归、历史seed1004两秒保持通过；独立审查已完成。
- closed-loop-pilot 只有101配对，两者正常timeout，shadow max0.0003756<=固定0.002，无物理异常，源/模型未变，子进程组清理通过。

## 新故障与未完成事项

pilot 19:51:35退出；19:52:22出现Xid120 GSP task exception、RPC UNLOADING_GUEST_DRIVER，继而Xid154要求GPU重置、桌面会话重启。19:58重启。完整101–108未启动，closed-loop目录/log不存在。

当前与故障前均X11；prime on-demand，内屏在Intel/i915，当前不是独显直连活动显示路径。细粒度Runtime D3开启，nvidia-persistenced已active。内核与验证日志未记录普通OOM，但没有总显存峰值，因此不能否认高占用，也不能证明“显存满导致崩溃”。更应排查GPU卸载/低功耗转换的驱动/GSP路径，当前只是推断。

完整报告：evidence/20261006-gpu-incident/REPORT.md。代码无总显存预算，且旧入口双网络驻留。继续GPU验证前需要拆分网络为独立进程串行、保存输入做事后shadow、加入分配器预算和总资源监控，并单独确认驱动/电源路径。不要仅加torch fraction就声称总显存已限制或GSP已修复。尚未更改BIOS、驱动、电源配置。

继续遵守原物理终止阈值J=0.5、trilinear/arm_bias/legacy/trilinear_v1 guard、lift/hold成功定义；101–108为配对噪声而非独立场景；2001–2050保留不使用。不操作机器人，不覆盖原模型/封存实验，不启动RL/BC训练。

## 恢复准备更新

用户已明确要恢复的是验证。新恢复入口完成：TRT/PyTorch单模型分进程串行、保留输入shadow、分配器预算及总资源采样、全部退出路径60秒观察、仅自有进程清理与独立physics session回收、跨阶段监控证据绑定。32项CPU回归及最终独立复审通过，原offline-final身份CPU复核通过。源快照和证据见 `evidence/20261006-checkpoint-validation-recovery/REPORT.md` 与 `recovery-cpu-manifest-v2.json`。

完整101–108仍未启动，不能标全部验证完成。前置条件是用户终端执行 `echo on | sudo tee /sys/bus/pci/devices/0000:01:00.0/power/control`；当前仍auto，sudo要用户密码，助手无法代输。设置后先完成TRT及其退出观察，再完成PyTorch闭环/shadow及退出观察。两阶段均须新的证据目录；任何Xid/资源失败都停止后续GPU任务，不自动reset。尚未改BIOS/Xorg/驱动。
