# 官方资料与验证范围

- https://mujoco.readthedocs.io/en/stable/XMLreference.html#flex-elasticity ：原生弹性是Saint Venant–Kirchhoff模型，面向有限转动、小应变；Young模量单位Pa，Rayleigh damping单位秒。
- https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters ：正格式solref时间常数应至少为步长两倍；阻尼比1为临界阻尼。材质弹性与接触约束软硬不是同一个参数。
- https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters ：等优先级摩擦逐分量取max，solref通常按solmix混合。
- https://mujoco.readthedocs.io/en/stable/computation/index.html#contact ：condim=4包含扭转摩擦，扭转摩擦系数单位长度；滚动项只在condim=6起作用。
- https://github.com/google-deepmind/mujoco/blob/main/model/flex/trilinear.xml ：官方示例，不是香蕉/硅胶材料标定值。

本机确认：香蕉—桌面实际condim=4，friction=[.8,.8,.3,.1,.1]，solref=[.011,1]。因此原XML桌面的.3扭转摩擦确实参与，而.1滚动项并未启用。柔体之间solref=[.002,1]。不能将桌面接触也误报为.002。

8控制节点是形变表示，仍有高分辨率四面体碰撞几何。不能把形变自由度不足等同于碰撞顶点不足。

目标：精确复现，单变量候选对照，保留小应变与正常抓取，加入实际物理和闭环回归。不声称获得实物材料标定或无限时长稳定性。
