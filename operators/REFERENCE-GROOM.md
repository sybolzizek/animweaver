# 从参考图制作自然披发

在仓库根目录执行一条命令。使用 AnimWeaver 配置的 Python、面部分割模型和 Blender。生成视频还需要 PATH 中的 ffmpeg。

```powershell
node media-tools/reference-materials/reference-materials.mjs groom Portrait.blend views new-groom --motion
```

- 输入由 portrait 输出、静止且保留 Portrait、Portrait rig、Neck、Eye.L/R 和皮肤材质槽 0 的头部工程。工程与发丝使用同一静止空间。会在新工程隐藏原有的 Part、Crown、Temple、Nape、Sweep。其他命名的自定义发型需先在副本中关闭。
- views 只放同一发型的 front.png、side.png，建议增加 back.png、top.png。支持 jpg、webp 及 Hair_Front_crop.png 等命名。每个方位只留一张。近正交、方形、头顶和发尾完整入画，正面眼鼻唇清晰，侧面自动判断朝向，顶视鼻子朝下。推断视图只能作为形状先验。
- 仅适用于有分缝、眼下两侧都有披发、耳侧形态近似对称的发型。缺少顶视时从中心起分。短寸、齐刘海、编发、扎发、重度遮挡和紧卷需另选算法。单侧照片无法确定另一侧耳后的形状。
- 输出目录必须全新。默认 --guides 600 --hairs 66000 --wet 0.24 --seed 42。短发数量额外按长发的 36% 生成。wet 控制聚束和粗糙度。色素从参考亮度估计，受曝光影响。
- 看 Reference groom 集合里的 Fitted hair 和 Part growth。Source guides 为隐藏的求解快照，修改它不会自动更新成品。发丝是 Blender 原生 Curves。--motion 增加 84 帧环绕和转头，Free length 逐点控制发尾的延迟旋转。延迟按示范动作预计算，换动作需重算，尚无肩背碰撞。绑定正式镜头时同时携带短发层并移除示范动画。

## 将披发接入穿着工程

用 `--asset-only` 替代 `--motion`，输出静止的 Groom.blend 并跳过棚拍。安装时只带入人物与发丝，按镜头重设灯光和摄影机。毛发求解使用发束非均匀采样、分缝边缘短发和随区域变化的弯曲相位。

以下代码在 Blender 中执行。space 是肩背服装共同的父物体。lo、hi 是该空间中覆盖肩部的包围盒角点，最高处避开下巴，最低处低于发尾。reach 大于预估陷入深度，gap 用发丝局部长度单位。支撑面只需算一次。

```python
from operators.groom_contact import envelope, support
cap = envelope([torso, *straps], space, (lo, hi))
support(hair, cap, reach=reach, gap=gap)
```

先装配惯性，再加支撑。几何节点按当前相对姿态逐点投射至衣物上表面，向坡下偏移。该方法适用于共同刚体运动的肩背和肩带。曲面滑移后仍可能局部穿插，不提供连续碰撞、自碰撞、摩擦、长度守恒或独立变形衣物的自动重采样。避免让发根进入投射区。可用 tests/check_groom_contact.py 在 Blender 后台验证局部空间与间距。

短毛使用 `surface_fibers.grow(surface, evaluate, count)`。evaluate 输入采样点和法线，返回逐点密度、长度和三维梳理方向。对齐参考后按可见区域混合色调，胡须边界需要渐隐。groom_finish.thin 通过半径分级控制疏密，wisps 从已有等长采样曲线生成短碎发，需继承原发对象的骨骼变换。不要用偏暗贴图单独判断颏底密度。解剖接缝应先在无遮挡侧光下检查。

## 近景发梢

侧面出现梳齿状硬边时，先检查分层发束的末端分布。用 `groom_sweep.feather_group(objects, seed=1)` 处理等采样的 Blender Curves，同一束的不同颜色层一起传入。它沿弧长改变末端长度，保留发根、控制点数量与绑定。参数 `drift` 以米计，`trim` 和 `spread` 是相对长度。对静态发束只执行一次，保留后续动态修改器。核对正面和侧面，尤其是近眼遮挡和耳前发际线。

## 排查顺序

1. 看 *_mask.png 的发尾、头顶和脸部开口，核对 fit.json 中的参考路径、投影、发缝轨迹和估计亮度。分割截断时先更换参考。先看 Profile，前额发根应位于眼侧，后脑发根在相反方向，正面无法验出前后颠倒。
2. 看 Part 和 Back。沿头皮独立采样的短发负责分缝处的连续覆盖。底层束的抬升需从零开始，最终长短发根均通过 evaluated 皮肤 BVH 贴合。检查发缝宽度、耳侧负空间和后脑波形。不要以增加总数量掩盖方向问题。
3. 看 Orbit.mp4 和五张静帧。转台的发尾扭转仅供观察，动作镜头仍需实测衣领接触。sample.log 和 install.log 分别记录头皮采样和 Blender 装配。
4. 扩展时复用 multiview_groom.HairView、hair_locks.lock_bundle、fiber.curl_layers、rain_groom、portrait_relief.add_strands。使用整数随机种子。按发束分配材质前把共享半径广播到 N×K，再以相同索引选取位置与半径。
5. 自动检查用 `node media-tools/reference-materials/reference-materials.mjs python media-tools/reference-materials/tests/check_reference_groom.py`。测试使用合成球面，视觉判断仍看原图和转台。
