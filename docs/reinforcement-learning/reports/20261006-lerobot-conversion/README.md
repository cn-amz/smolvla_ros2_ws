# pick_banana 原始数据转换审计（2026-10-06）

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261006-lerobot-conversion)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261006-lerobot-conversion/README.md)。

本轮用户授权将本机原始遥操作数据转换为 LeRobot，供未来直接策略微调。不会操作机器人或启动模型训练，也不会上传数据。

源数据 `/media/kaly-guo/gello_data/pick_banana`，磁盘 `/dev/nvme0n1p6` 以只读方式挂载。50 个 raw v2 session，60,452 个控制记录：405 个未 engaged，67 个启动时缺少双相机引用，保留 59,980 帧。包括 ramping 4,302 帧、teleop 55,678 帧，保持历史模型数据口径。

## 输出与状态

候选正式目录 `datasets/pick_banana_50ep_lerobot_v3_20261006`（相对工作区）。转换只写同名 `.partial` 暂存目录；当前状态见 progress.json，逐项验证进展见 validation-progress.json。只有 publication.json 状态 published、正式目录内 VALIDATED.json 存在且 INCOMPLETE 不存在，才表示本次交付完成。不要训练 `.partial` 或 smoke 数据。

## 数据约定

- LeRobot v3.0，名义50Hz，一条原始session对应一个episode，按session名称排序。
- 状态与动作均 float32[7]：6个关节绝对角度（原数据坐标约定、rad）＋夹爪闭合比例。
- state_grip = 1 - measured_position_0_1000/1000；action_grip = control_0_255/255；0开1闭。
- 24帧无夹爪测量，用当帧command补齐，在 source.gripper_measured 标记0。这是显式近似，不称为测量。
- observation.images.wrist_rgb / external_rgb：原始RGB、480×640、原始朝向，不交换相机、不翻转颜色/图像；H264 CRF18 yuv420p有损编码，原始无损.npy保持原样。
- 原始depth仍在只读源目录。本次模型只用双RGB，不将深度加入训练输入。
- task保留模型导出的完整指令“pick the banana and place it on the white paper”。不要把演示任务错误重标为纯lift/hold；当前RL环境任务只测lift/hold，是另一项已知任务范围差异。

## 时间与可追溯性

原始采集间隔中位约23ms，与名义50Hz不完全相同；不偷偷重采样，LeRobot timestamp使用frame_index/50以对应已有模型。每帧额外保存真实 source.timestamp_ns、原始events行号、两路frame_id及相机时间戳。数据使用tick已关联的最近历史相机帧，禁止选择未来帧或跨中间缺帧压缩时间。

原数据机器人/夹爪测量本身异步采样，不能把保存的每个state都当成新鲜的50Hz硬件测量；对应events仍可追溯。audit.json记录全部session metadata/event SHA、排除行号、相机年龄与控制间隔分位数。source-images.json在转换完成时记录全部实际使用的RGB源文件SHA。

## 与旧模型的关系

保留帧数59,980与旧导出记录一致。重建后的均值/std与旧norm.npz逐维最大误差分别：state mean6.95e-7、std1.14e-5；action mean1.92e-6、std3.04e-5。这强烈支持数值字段和筛选口径对应，但不是服务器原始训练预处理、相机特征名称、episode顺序和codec的逐位复现证明。

未来加载原始checkpoint时仍需核对输入特征映射、resize/crop、任务分词及归一化processor。优先沿用checkpoint自己的归一化参数，不根据当前数据自动覆盖旧模型processor。50条示教已经用于基座训练，因此从中再划分的数据不能宣称是基座未见的最终测试集。

## 环境与验证

现有 smolvla_ur5e 安装 lerobot0.6.0 与 PyAV18，导入因 av.option 不存在失败。独立 `.venv-dataset` 继承该环境依赖，单独安装 av16.1.0，未降级原环境。默认PyPI CDN超时后从清华镜像安装；日志保留。

5项转换语义测试通过；8帧smoke的官方writer、全部视频解码、官方loader读取与50步chunk回合边界填充通过。全量验证脚本随后检查所有数值字段与原始记录一致、两路全部帧可解码、每条轨迹首中末共150个样本通过官方loader；图像有损压缩误差显式统计。验证器拒绝Python -O，避免完整性assert被禁用。

源代码和测试快照在 source-snapshot/，没有修改原来的单session converter。该旧脚本的gripper state方向不适用于当前模型，并会因最早engaged帧缺图而退出，本次不用它。
