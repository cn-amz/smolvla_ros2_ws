# 交接：LeRobot 数据转换完成（2026-10-06）

用户要求将本机原始数据转换用于未来SmolVLA网络微调。本轮仅做数据转换和验证，没有训练模型、操作实机或上传数据。

正式数据集：`datasets/pick_banana_50ep_lerobot_v3_20261006/`；加载代码与注意事项见其README.md。原始 `/media/kaly-guo/gello_data/pick_banana` 所在盘起初未挂载，本轮通过udisks以只读方式挂载，不修改源数据。

50轨迹、59,980帧、名义50Hz、两路RGB480×640、7维状态/动作，夹爪0开1闭；包含ramping4302帧，缺失gripper24帧显式command fallback，原始timestamps/frame ids/事件行号保留。均值/std与部署模型norm最大差3.04e-5。实际采集约23ms间隔，未重采样；不能将名义50Hz宣称为实际同步采样率。

LeRobot0.6＋PyAV18导入不兼容；独立`.venv-dataset`继承smolvla_ur5e依赖，仅覆盖av16.1，原推理环境未改。所有转换输出经.partial暂存，在全部数值逐帧相等、双视频119960帧完整解码、150个官方loader样本、50动作chunk与padding及批次验证后发布。

证据目录 `docs/reinforcement-learning/evidence/20261006-lerobot-conversion/`，核心文件audit.json、validation.json、publication.json、completion.json、source-images.json。转换脚本 scripts/convert_pick_banana_lerobot.py；验证发布脚本 scripts/validate_pick_banana_lerobot.py。独立审查发现的部分数据误发布、Python-O禁用assert问题均已处理。

下一步仍是取得原始训练checkpoint及processor配置（服务器 /home/public_wx/ghl/smolvla/train/run_gripper/checkpoints/015000/pretrained_model），核对图像特征映射、归一化和推理行为，然后实现动作专家RL微调。当前数据可被官方LeRobot加载，不能据此声称与服务器原预处理逐位相同。原50条演示已用于基座训练，不能作为真正未见最终集。
