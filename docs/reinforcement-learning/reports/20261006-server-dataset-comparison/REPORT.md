# 本地转换数据与服务器原训练数据核对（2026-10-06）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261006-server-dataset-comparison)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261006-server-dataset-comparison/REPORT.md)。

结论：本机这次转换的是服务器原模型使用的同一批数据。全部数值帧、轨迹顺序、任务文字和官方数值统计完全相同；视频抽查的相机来源和帧时间相同，像素因编码参数不同而有小差异。不能把后续模型效果问题归因于这次转换把动作、夹爪方向或轨迹顺序改错。

这并不能判断当前抓取失败主要来自模型容量、训练不足还是仿真与实机差异。此次没有进行模型推理、闭环成功率评测或训练。

## 实际读取的位置

- SSH：`ubuntu@10.9.198.55:6162`，复用用户在本机输入密码建立的临时共享连接。
- 原 checkpoint：`/home/public_wx/ghl/smolvla/train/run_gripper/checkpoints/015000/pretrained_model`。
- 当前原训练数据：`/home/public_wx/ghl/smolvla/datasets/pick_banana_gripper`。
- 本地转换数据：`datasets/pick_banana_50ep_lerobot_v3_20261006`。

保存的 `train_config.json` 仍引用迁移前的 `/home/public_wx/ghl/datasets/lerobot/pick_banana_gripper`，该路径目前不存在。当前训练脚本引用的是上面的有效路径。微调时应传入当前实际路径。

## 比对证据

| 检查项 | 结果 | 范围 |
|---|---|---|
| 轨迹与帧数 | 50 条、59,980 帧相同 | 全量 |
| 7 维状态、7 维动作 | 每个值完全相同，最大差 0 | 全量 |
| episode/frame/global/task index、timestamp | 完全相同 | 全量 |
| 每条轨迹长度与顺序 | 完全相同 | 全部 50 条 |
| 任务文字 | `pick the banana and place it on the white paper` | 原数据与部署脚本 |
| state/action 官方 mean/std/min/max/count | 完全相同 | 全量元信息 |
| checkpoint mean/std 与本机部署 norm.npz | 全部 7 维完全相同 | 四组张量 |
| 原始 events/session/相机校准等文件 SHA256 | 250/250 相同 | 全部 50 条 |
| 原始 RGB 文件 SHA256 | 60/60 相同 | 10 条轨迹，每条首/中/末、两路相机 |
| 视频抽查时间误差 | 最大约 `2.3e-13` 秒 | 同上 60 帧 |
| 本地与服务器视频像素 MAE | 平均 1.433，最大 2.372 / 255 | 同上 60 帧 |
| 图像/状态/动作预处理方法 | 本机与服务器 AST 完全一致 | 三个实际库方法 |

相机映射：本地 `observation.images.wrist_rgb` 对应服务器 `observation.images.camera1`；本地 `observation.images.external_rgb` 对应服务器 `observation.images.camera2`。原转换脚本和视频抽查均支持此映射。

两边均为 LeRobot v3、50 Hz、480×640 RGB。服务器视频为 H.264 / CRF 23 / ultrafast / GOP 12；本地为 H.264 / CRF 18 / fast / GOP 2，所以压缩后的像素不逐位相同。没有全量逐像素比较所有视频帧。

夹爪语义相同：动作 `ctrl/255`，状态 `1-position/1000`，0 张开、1 夹紧。24 个缺失反馈帧在本地带有来源标记；其最终状态值也与原训练数据完全相同。本地额外 `source.*` 列用于审计，不进入策略输入。

前一轮审计中的约 `3e-5` 差异来自另外用高精度重算统计与导出统计比较；此次直接比较两边官方 `meta/stats.json`，数值统计完全相同。

## 微调加载时需要适配的地方

原 checkpoint 的 `config.json` 和 preprocessor JSON 保留了旧配置：state shape `[6]`，camera1/2/3 shape `[3,256,256]`，另有 `empty_camera_0`。实际数据和归一化张量均为 7 维、两路 480×640。实际网络的 state/action 投影输入都补齐到 32 维。

读取实际实现并做 CPU 预处理检查确认：`prepare_state` 保留全部 7 维；原配置在两路有效相机后生成一个被 mask 的空相机。因此这些旧描述不能证明模型丢失了夹爪或训练成了三路真实相机。

但本地语义相机名直接传入旧模型会报“所有相机特征缺失”。后续加载必须显式重命名，再更正特征配置。更正时仍保留 **一个 mask=false 的空相机**、512×512 等比例 resize/pad 和原相机顺序；只留下两路真实相机特征会改变原图像前缀结构。

`training-input-contract.json` 给出了所需映射与特征配置。`check-input-contract.py` 用真实预处理方法验证：更正前后两路实际图片及一个空相机的结果完全相同，mask 为 `[true,true,false]`，state 补齐后为 `[1,32]`，全部 7 个状态通道保留。这不是完整模型加载或 PyTorch/ONNX 一致性评测。

原库的训练入口会显式使用 dataset stats 覆盖 processor stats。此次两边官方 state/action stats 相同，但后续加入新在线数据时应显式固定原 checkpoint 的归一化参数，避免短闭环对照时改变输入尺度。图像的归一化策略为 VISUAL=IDENTITY，再由 `prepare_images` 转为 `[-1,1]`；不要额外套 ImageNet 归一化。

## 原训练配置

本次确认的 gripper 版本是从先前 `run/checkpoints/015000` 再微调 15,000 个优化步，seed=1000。保存配置为 batch size 4，当前训练脚本为 4 卡 DDP、有效 batch 16，约 4 次遍历这 59,980 帧。expert_only=true、train_state_proj=true、冻结视觉编码器、未使用 PEFT；AdamW lr=1e-4，warmup=1000，调度 decay_steps=30000。数据增强关闭，没有独立验证划分，chunk=50、flow steps=10。

以上是配置与脚本证据，不代表本轮重新验证了历史训练收敛或成功率。

## 证据与复现

- `numeric-comparison.json`、`numeric-recheck.json`：全量数值、任务、轨迹顺序、checkpoint 归一化。
- `dataset-stats-comparison.json`：两边官方统计。
- `raw-metadata-comparison.json`：250 个源文件哈希。
- `camera-comparison.json`、`camera-samples/`：60 帧视频抽查。
- `checkpoint/`、`server-snapshot/`、`server-code/`：读取的原文件快照；未下载大模型权重，仅保留权重头信息。
- `preprocessing-code-comparison.json`、`input-contract-validation.json`：实际代码与适配检查。
- `manifest.json`：本目录文件 SHA256。

从 workspace 使用 `.venv-dataset/bin/python` 执行 `compare-numeric-data.py`、`compare-camera-samples.py`、`check-input-contract.py` 可复核。CPU 检查可设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_CACHE=/tmp/smolvla-server-compare-cache`。

服务器只做读取，本地正式数据、checkpoint 和冻结的评测协议均未修改；未操作实机或启动训练。
