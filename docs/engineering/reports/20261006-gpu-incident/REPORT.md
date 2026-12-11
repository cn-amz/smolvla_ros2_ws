# GPU 故障排查：2026-10-06

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261006-gpu-incident)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261006-gpu-incident/REPORT.md)。

已证实的是 NVIDIA GSP 固件异常；目前不能证明是显存耗尽，也不能证明是模型代码本身的 CUDA 越界。验证代码确实缺少整体显存预算与总峰值监控，必须补齐，但这与本次故障的因果关系尚未建立。

## 当前与故障前的显示模式

- 当前 `loginctl Type=x11`；上次启动的 GNOME 日志同样显示 X11。
- Lenovo 83JJ，Intel Raptor Lake-S UHD + RTX4060 Laptop 8GB；`prime-select query=on-demand`，switcheroo 默认显卡为 Intel。
- 实际连接的内屏 `card1-eDP-1` 属于 Intel PCI 0000:00:02.0 / i915；NVIDIA `display_active=Disabled`。当前活动内屏使用核显，不属于独显直连显示路径；未读取或更改 BIOS 的 MUX 配置。
- NVIDIA 驱动 580.173.02，细粒度 Runtime D3 开启，PCI power/control=auto；采样时 runtime_status=suspended。nvidia-persistenced 服务已 active，不能简单把问题归为服务未启动。
- 重启后采样 NVIDIA 显存为 15 MiB，无计算进程残留。

## 事件顺序

| 中国标准时间 | 证据 |
|---|---|
| 19:51:35.787 | seed101 pilot 退出；所拥有物理进程组清理完成，returncode=0 |
| 19:52:22.300 | Xid120：GSP task exception，cause=0x8；RPC buffer 当前函数47 `UNLOADING_GUEST_DRIVER` |
| 19:52:22.312 | Xid154：GPU Reset Required |
| 19:52:27 | GNOME/X11 会话重新启动 |
| 19:52:29 至重启前 | nvidia-modeset 反复 Error while waiting for GPU progress |
| 19:58:14 | 当前系统启动 |

第一条 Xid 发生在 pilot 进程清理后 46.513 秒。上次启动的完整内核记录未发现 OOM-kill / Killed process / Out of memory，offline-final 和 pilot 日志也未发现 CUDA OOM 或 traceback。没有总显存峰值采样，因此不能排除曾有高显存占用，更不能从“没有 OOM 日志”反推出显存一定充足。

[NVIDIA 官方 Xid 说明](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html) 将119/120归入 GSP 执行或 RPC 错误；154记录所需恢复动作。结合 UNLOADING_GUEST_DRIVER、任务退出后的时间关系和 Runtime D3，**推断**应优先排查 GPU 卸载/低功耗转换时的驱动、GSP 与笔记本混合显卡兼容性；尚未完成因果对照，不能称为已确认根因或声称禁用休眠一定解决。

## 代码中的资源缺口

- `verify_direct_closed_loop.py` 同时驻留 TRT 和原 PyTorch 网络并进行 shadow；没有配置 PyTorch allocator 上限、CUDA EP arena 上限、显式 TRT workspace 预算或进程外总显存监控。
- pilot 实际 provider_options 中 CUDA gpu_mem_limit=18446744073709551615；TRT trt_max_workspace_size=0（未显式设置预算）。本次不根据该版本的0值推断一个已验证的整体上限。
- offline 的 peak_gpu_allocated_bytes≈2.16GiB 是 **PyTorch allocator** 的峰值，不包含 ORT/TRT、CUDA context 和渲染，不能用它证明整个验证只用了2.16GiB。
- [PyTorch 的 fraction](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.set_per_process_memory_fraction.html) 只约束其缓存分配器；[CUDA EP gpu_mem_limit](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) 只约束该 arena；[TRT workspace](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) 是引擎工作区参数。任何一个单独参数都不能当作所有库、所有进程共用的硬上限。

继续验证前应将 TRT/PyTorch 网络拆成独立进程串行执行，利用保存的图像、state、noise、RTC leftover 做离线 shadow；分别设置分配器预算，加入进程外总显存及系统内存采样和超额停止。GPU 电源/驱动故障需要单独排查，不能用“加了显存限制”冒充已修复 GSP 问题。当前未启动新 GPU 计算，未修改 BIOS、驱动或电源配置。

## 验证进度

原 checkpoint 严格加载、32组完整动作接口离线对齐、非零有限梯度、15项 direct 测试、12项物理回归、seed1004 两秒保持通过。seed101 的实际 TRT/PyTorch pilot 两者均正常 timeout，shadow 最大误差0.0003756，小于固定0.002门槛；没有越界或数值异常。

完整101–108闭环 **尚未启动**，不能宣称完整验证结束。没有训练或修改原模型。

原始入口：`diagnosis.json`、`previous-boot-kernel.json`、session/prime/switcheroo/gpu/persistence/nvidia-*.txt；pilot 证据在 `../20261006-checkpoint-validation/closed-loop-pilot/`。

## 补充：能否单独重置而不影响桌面

用户进一步询问是否有“要求重置 GPU 但不卡住系统”的设置。只读检查发现：虽然内屏由Intel驱动，Xorg PID2808仍打开/dev/nvidia0、/dev/nvidiactl、/dev/nvidia-modeset以及NVIDIA DRM card2；因此显示服务器并未与NVIDIA完全解耦。原“核显负责内屏”的结论成立，但不能延伸成“GPU故障与桌面已隔离”。

GPU PCI reset_method=flr bus，仅证明PCI层公开这些方法，不证明NVIDIA驱动在本机允许或能成功恢复；没有执行reset。服务active但实际persistence_mode=Disabled，ExecStart有--no-persistence-mode，也不能把服务active视为持久化模式已启用。

[NVIDIA nvidia-smi 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html)要求root、目标GPU无CUDA/图形/监控应用占用，且明确reset不保证成功。当前Xorg占用不满足该前提，不应直接执行reset或自动调用PCI bus reset。可配置纯Intel的Xorg并关闭AutoAddGPU，让NVIDIA只用于计算；配置生效和隔离效果需在重新登录后重新核对设备占用，[Xorg 官方发行包手册](https://manpages.ubuntu.com/manpages/noble/man5/xorg.conf.5.html)说明AutoAddGPU控制udev GPU自动添加。这会影响独显图形offload和接在独显上的显示输出。

对本次疑似卸载/低功耗路径，更适合先做临时power/control=on的对照（恢复为auto），阻止GPU进入Runtime D3；这不是自动重置，也没有证明能消除Xid120。长期选项NVreg_DynamicPowerManagement=0x00可关闭RTD3；专有驱动另可测试NVreg_EnableGpuFirmware=0以禁用GSP，但应分开实验、记录回滚，不能与多个配置同时修改后混淆因果。[580系列RTD3手册](https://download.nvidia.com/XFree86/Linux-x86_64/580.95.05/README/dynamicpowermanagement.html)、[本机580.173.02的GSP手册](https://download.nvidia.com/XFree86/Linux-x86_64/580.173.02/README/gsp.html)。这些设置尚未应用。

最终不存在“保证GSP崩溃后系统不卡”的单一开关。减少触发、隔离桌面、终止所拥有计算任务后尝试恢复是不同层面的措施，不能把自动脚本超时当成内核/GPU已恢复。
