# 腕部相机方向协议：几何修正与闭环验证

> 报告阅读版。日志、模型、轨迹及原始记录见[实验目录](../../../../experiments/reinforcement-learning/runs/20261001-wrist-camera-convention)；[原始正文](../../../../experiments/reinforcement-learning/runs/20261001-wrist-camera-convention/README.md)。

实验于2026-10-01开始、10-02完成。承接用户提供的原始50条示范，见邻目录 `20261001-demonstration-audit/README.md`。真实机器人30–40%成功率是用户经验估计；仿真任务只检验抬升保持，不检验放到白纸上，两者不能直接当成相同成功率。

## 根因与修正范围

同一实测初始关节姿态下，旧仿真腕部图像与原始RGB方向相差180°。独立变换核验表明旧相机使用Park光学外参乘Ry(pi)，而MuJoCo渲染相机应使用Park乘Rx(pi)。仅修改腕部render camera的局部quaternion，修正后的变换最大误差5.616e-7；暖渲染后外部相机像素不变。示意图：`../20261001-demonstration-audit/camera-comparison.png`。

新增显式参数 `wrist_camera_convention='legacy'|'opencv'`，默认legacy保留历史复现。opencv仅旋转腕部render camera，不修改相机body/site、惯性、碰撞、机器人或香蕉状态。已接入RL环境、子进程握手、逐tick日志、训练配置过滤、预检参考选择及两个评测入口。本次未扩展ROS硬件链路，也未修改共享gello模型XML。

**几何方向正确不等于模型观测已与训练完全对齐，更不等于抓取问题解决。** 服务器的cam1/cam2映射、旋转/裁剪/归一化及转换脚本尚未提供。当前保留该可选协议，不能据本次结果宣布它已通过训练前的性能验证。

## 回归与参考

- 新测试旧代码先失败，修正后通过：`tests/physics-red.log`、`tests/rl-red.log`及green/full-suite日志。
- 完整物理测试70项通过（85.876s）；RL测试85项通过（6.10s）。物理suite中既有诊断fixture产生的警告不计为闭环数值故障。
- 相同动作下两种相机协议物理状态、形变逐位相同；body、site、其他camera与碰撞属性不变。
- seed1004在none/arm_bias下均保持健康的正常pad_compression model_limit。
- 原正常成功seed102的1350tick轨迹，在新相机协议下reset/replay两次均与原state/J零误差，最终完整物理状态逐位相同（39.55s）。这是已记录动作回放，**不是新策略闭环成功**。
- 新seed0零残差参考两次GPU运行均timeout，30s/3000tick、无model_limit；两次state、banana_center、applied_ctrl、J最大差均0，墙钟49.30/46.86s。新参考CPU回放3000tick，state/J/center/clearance最大差0、健康（40.58s）。该参考用于确定性检查，不能当成成功抓取参考。
- 独立只读审查见 `review-notes.md`；没有执行危险的模拟子进程清理测试。

## 闭环对照

协议：trilinear + arm_bias，固定场景、FP32、同种子101–108，zero与fixed_grip(+.01)，30s上限，保护开启，原成功判据不变。只改变相机方向；没有叠加扩大手臂残差或奖励修改。GPU预检及串行运行记录已保留。

完整结果由 `closed-loop/summary.json` 和 `paired-analysis.json`记录；可运行 `python3 analyze_pair.py` 重新生成配对统计。逐tick轨迹全部存于 `closed-loop/trajectories/`。结局按success/drop/timeout/model_limit/physics_error分别报告。双侧接触只表示检测到两侧接触，不等于稳定夹持。

| 相机协议 | 方法 | 成功/掉落/超时/model_limit/数值异常 | 回合墙钟合计 |
|---|---|---|---|
| legacy | zero | 3/0/5/0/0 | 280.84s |
| legacy | fixed_grip | 5/0/3/0/0 | 255.42s |
| opencv | zero | 0/0/8/0/0 | 389.53s |
| opencv | fixed_grip | 0/0/8/0/0 | 393.80s |

新协议16回合均timeout；15回合未形成双侧接触，fixed_grip种子102在28.24s才首次双侧接触，最高底部离桌9.41mm，未达3cm/2s要求。zero相对旧协议3/8降到0/8，fixed_grip从5/8降到0/8；**没有性能改善，不能称抓取问题已解决**。新回合墙钟合计783.32s（不含模型加载/预检），无正常model_limit或真实数值异常。相同固定场景的配对样本不能外推实机成功率；新方向协议暂不用于启动训练。


## 当前归因与下一步

1. 已证明并修正为可选协议：腕部成像坐标约定；此前重力下垂与离散体积假越界也有独立环境证据。不能把全部失败归咎于50条示范。
2. 已证明策略在仿真中输出的目标存在接近/抬升问题；模型在真实机器人上也会抓空（用户经验）。但没有训练曲线或训练集重放误差，不能据“50条”判定欠拟合，也不能算出模型/环境各占多少。
3. 视觉差异仍在：banana几何/材质、背景与近似布局；腕部XML fovy=42°，数据标定相当于43.184°，焦距约差3.1%，主点偏移约(11.07,5.71)px。本次没有把内参差异混入方向对照，见 `../20261001-demonstration-audit/intrinsics-audit.json`。
4. 需要服务器checkpoint的config/train_config、原始session转换脚本和训练数据features/相机映射。先核实这些契约，再用真实示范输入做离线动作误差分析（首次夹爪闭合前后分段），随后检验图像对齐与闭环性能。现有ONNX权重已经在本地，无需再传。
5. 暂不启动奖励修改或3×8192训练，更不扩大到32k/80k。持出种子2001–2050未使用，未连接真实机器人，原数据只读。

## 复现与溯源

`before/`、`source-snapshot/`、`source-sha256.json`记录修复前后；`closed-loop/protocol.json`及其source snapshot记录评测依赖；`additional-source-snapshot/`记录挂载、相机XML、部署runtime、当前本地转换器等外部依赖（本地转换器不是服务器来源证明）。worker manifest记录模型SHA256、运行库、完整物理参数与参考自测。`manifest.json`封存本目录文件。

评测命令：

```bash
.venv-rl/bin/python scripts/evaluate_pad_protocol.py --output <新目录> \
  --volume-measure trilinear --gravity-compensation arm_bias \
  --wrist-camera-convention opencv --arm-residual-multiplier 1 \
  --retain-trajectories --config <本目录>/config.json \
  --methods zero fixed_grip --seeds 101 102 103 104 105 106 107 108
```
