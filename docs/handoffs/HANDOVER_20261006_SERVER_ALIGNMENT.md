# 交接：服务器原训练数据对齐（2026-10-06）

用户在 VS Code 使用密码 SSH。用户随后在本机建立了临时 master socket `~/.ssh/smolvla-server.sock`，本轮复用其访问 `ubuntu@10.9.198.55:6162`，只读获取原 checkpoint 配置、processor、数据元信息及数值 Parquet，抽查视频。不要假设连接永久存在，不保存密码。

完整报告与原文件快照：`docs/reinforcement-learning/evidence/20261006-server-dataset-comparison/REPORT.md`。

已确认本地转换与当前服务器 `smolvla/datasets/pick_banana_gripper` 是同批数据：50/59980，全部 state/action/index/timestamp 完全相同，官方数值 stats 完全相同，checkpoint stats 与本机部署 norm 完全相同；250 个原始元信息/事件文件哈希和 60 张抽查原始图片哈希完全相同。视频 60 帧抽查平均 MAE 1.433/255、最大 2.372/255，编码参数不同，未全量逐像素比对。

后续微调必须完成相机映射：wrist_rgb→camera1，external_rgb→camera2；纠正旧 checkpoint 配置的 state6→7 和相机尺寸，保留一个 masked dummy camera、512×512 padding、原 checkpoint normalization。`training-input-contract.json` 和 CPU 真实方法检查已给出证据；没有加载网络权重、做 PyTorch/ONNX 对齐或启动微调。原训练入口会用 dataset stats 覆盖 processor，后续在线新数据需要避免无意改动归一化。

原 train_config.json 引用的旧数据路径已不存在，实际数据在 `/home/public_wx/ghl/smolvla/datasets/pick_banana_gripper`。Checkpoint 仍为 `/home/public_wx/ghl/smolvla/train/run_gripper/checkpoints/015000/pretrained_model`。原 gripper 版本从先前 run/015000 续微调 15000 步；4卡×batch4、约4遍演示、expert_only 和 state_proj 训练、未使用LoRA、无独立验证集。不要将配置陈旧误称为已证实的历史训练根因。

本轮没有更改服务器、本地正式数据或冻结评测协议，没有实机操作。下一步才是加载原网络、适配上述输入、完成 PyTorch/ONNX 对齐与短闭环，再实施网络本身的 RL 微调。
