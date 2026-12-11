# 原始50条示范与模型输入契约审计

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261001-demonstration-audit)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261001-demonstration-audit/README.md)。

数据路径由用户提供：`/media/kaly-guo/gello_data/pick_banana`。这里只读原数据；所有分析、抽样图像与日志写入本目录。

## 已确认的数据对应关系

- 50个原始session，双相机引用完整、engaged且关节状态/动作可用的tick合计**59,980**，与模型deploy_config的`50ep/59980frames`完全一致。
- 六关节state均值与导出norm.npz最大绝对误差约5.3e-7；七维action均值最大误差约1.92e-6。均值/方差计算精度可能不同，这不是逐帧训练数据重建证明，但强烈支持就是该模型的数据来源。
- 原始夹爪position_0_1000是开度方向。转换为闭合比例`1-position/1000`（24个缺反馈tick按command closure补）后，state第7维均值.268767049、std .318835750；与导出参数差分别为-6.95e-7、+6.40e-7。
- 因此当前仿真state第7维“0开、1闭”的方向与模型一致。`session-audit.json`里的`state_command_closure`是对“用指令代替反馈”这个候选解释的计算，不是最终训练state；正确对照见`gripper-contract.json`。
- 当前本地`gello_teleop/data_collection/convert_to_lerobot.py`会直接使用position/1000，**与此导出模型的state约定不一致**。没有证据表明服务器用过这份当前本地脚本；不能以它重建训练集或擅自倒转部署state。仍需服务器转换脚本。
- session持续15.43–39.59s，中位27.63s；首次command closure>.5发生在5.63–16.95s，中位11.34s。这个阈值不是抓取成功标签。
- 两路均有640×480 RGB原始图像；各session腕部图像年龄中位约14.4–15.0ms，外部约17.3–18.4ms。没有把这些时间差改为新的仿真延迟协议。

## 新发现：腕部成像方向相差180°

`camera-comparison.png`对比第一条示范的初始实测关节姿态：原始示范、旧仿真、修正相机约定后的仿真。物体布局/形状/材质仍为近似，不能称像素匹配。

原始腕部视图中白纸在右侧、香蕉在左下；旧仿真白纸在左上、香蕉在右上。独立同姿态变换核验（camera-probe.json）：

- 旧挂载把相机render frame写成Park光学外参乘Ry(pi)。
- MuJoCo camera沿-Z看、+X向右、+Y向上，OpenCV光学系则+Z向前、+Y向下，因此正确渲染相机应为Park乘Rx(pi)。依据：[MuJoCo相机坐标说明](https://mujoco.readthedocs.io/en/stable/modeling.html#cameras)。
- 旧/正确方向误差为180°。仅将render camera绕本地Z旋转180°，得到正确约定；完整变换与预期最大误差5.616e-7（编译XML数字舍入），不需移动相机body、site或机器人。
- 暖渲染后外部相机像素逐位一致。最初未经暖渲染的相等断言失败，保留`camera_probe_initial.py`与`camera-probe.log`；加入渲染资源预热后重新比较，结果在`camera-probe-warmed.log`。没有删除首次失败证据。

这要求修正此前“主要是小模型”的归因强度：已证明策略目标存在偏差，但它可能受到错误观测影响。不能仅凭策略输出错误，把原因都归为50条示范不足。几何方向修正是否改善任务成功率，必须单独闭环验证；见邻目录`20261001-wrist-camera-convention/`。

## 尚缺服务器文件

已询问这版15000步模型的训练配置、原始session转换/处理脚本。重点核对：cam1/cam2映射、裁剪/缩放/旋转、state/action归一化、时间对齐、训练超参数。无需重新传现有ONNX权重。没有拿当前本地转换脚本冒充服务器版本，也没有训练任何新权重。

## 复现与证据

- `audit_sessions.py`：50个events.jsonl只读扫描，源文件sha256保存于session-audit.json；不会读取深度大文件或修改数据。
- `camera_probe.py`：临时模型上同姿态渲染检查，物体不参与任何辅助抓取。
- 18张抽样PNG是3个session各初始/首次闭合/末尾两路原始RGB数组的无损编码，不用于训练，也不构成50条任务成功判定。
- 数据图像尚有显著外观差异：桌面背景、纹理、软香蕉几何/颜色。没有因为修正方向就宣称仿真与实机一致。
- `verify_samples.py`已逐像素验证18张PNG与源RGB数组相同，原图路径及sha256见`sample-provenance.json`。
- `intrinsics-audit.json`保存50份原始内参文件的路径/哈希（color标定均相同）。腕部XML的42°垂直FOV对应约625.22px焦距，数据fy为606.42px（约差3.1%），等价FOV为43.184°；原始主点相对图像中心偏移约(11.07,5.71)px。本轮只改方向，没有同时改内参。
