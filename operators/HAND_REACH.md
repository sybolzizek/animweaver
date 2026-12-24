# 双手持物与避让

适合已有 MakeHuman 四边面人体、同索引肩部拟合、可见圆柱形小道具的镜头。单位和刚体变换必须一致。使用 Python 和 Blender 分两步装配，未包含在 wear 命令里。

1. Python 端调用 `hand_capture.prepare(core, targets, fitted, scale, offset)`。输入的 fitted 须保留原始人体顶点顺序，即使已裁去前臂的面。由两侧上臂拟合恢复腕部和指节，检查肩、肘、腕长度。scale 和 offset 使用原人体到当前局部空间的等比变换。
2. 用 `revolved_profile` 读取黑底、单物体、轴向竖直的红色筒体照片。返回半径与罩长占比、主色。遮挡处按绕轴对称补全。其它颜色或非圆柱物体请另给测量值，任意网格接触可用 grip_ik.GripProbe。
3. 掌心坐标按中指方向、掌面横向法线和叉乘建立。用 `curl(data,'R',cylinder=(center,radius,height),subdivided=True)` 原地预弯手指，留出小指自由度。该模式用一级 Catmull-Clark 内部四边面模板估计细分后接触。多级细分和最终变形仍需单独检查。左手可用 `curl(data,'L',flex=...)` 预设弧度。手势在本轮为固定形状。
4. Blender 端用 hand_reach.cage 恢复上身，weld、socket_binding 后再 rig_for、bind。pose 接受同一父空间的腕部目标、肘极向量及手掌四元数。复用 grip_ik.reach 和原生保体积骨骼修改器。shells 依据优势关节权重切分表层。护持手与道具不共享刚性父级，逐帧提供目标，未做碰撞动力学。
5. 单视图材质先用 strip_capture.strip 校正边缘，再在参考姿态用 strip_bind.register 写静止坐标，背向部分渐隐。pocket_prop.burner 的火焰为透明发光曲面和气流形态键，灯光另绑火芯，面积灯不能直接沿用原场景朝向。

## 检查

`blender -b scene.blend --python-exit-code 1 -P tests/check_hand_prop.py -- hands.npz "Full reach" "Articulated inlays" "Pocket ignition" Aura`

按顺序输出帧号、拇指至小指采样点对圆柱包络的有符号距离、护手与火焰中心线的最近距离（毫米）、相机到中心线采样点未被护手遮挡的比例。此测试使用右手握持、左手护持、每截面 48 点的火焰网格。负值表示局部压入。结果没有考虑全部场景遮挡、真实接触压力或皮肤压缩。

## 已绑定手套缺少手指骨时

若网格仍有五指各三节的蒙皮权重，可用 contact_wrap 生成局部接触形变。先取关闭旧握姿形态键的骨架求值结果。把每帧顶点变到握持物局部空间，轴线取 Z，截面中心在原点，指列沿负 Z 排列。以下数组使用同一单位和顶点顺序。

```python
from operators.contact_wrap import conform, diffuse, limit_stretch

# weights 的形状为 (5, 3, N)，从拇指到小指，每指从近到远。
goal = conform(points, weights, radii, spacing, outer=secondary)
wrapped = diffuse(points, goal, weights, edges)
result = limit_stretch(rest, points + alpha * (wrapped - points), edges)
```

radii 是指节中心的椭圆半径，需计入手套厚度。alpha 是本手在当前帧的接触权重。双手分别在同一份输入上计算位移，相加后再投影边长。回写缓存须逆变换至物体空间并避免重复蒙皮。检查接触前、交接中、接触后的边长比和压入深度。迭代上限会留下残差，不能把 limit 当成实测最大拉伸。此近似不求关节力矩或手指自碰撞。非椭圆接触仍可用 grip_ik.GripProbe 检查。

## 道具上的目标点和辅助接触

已完成握持后，可用 `contact_dock.aim_held` 以道具上的一个点为目标解腕肘。输入当前标记的世界位置、目标世界位置和手臂局部空间的肘朝向。骨架使用等比缩放。保留掌心相对道具的变换，搜索绕长轴的旋转和倾角。障碍球只参与代价计算。返回的 `residual_mm` 只量标记点，指腹间隙、遮挡及手臂碰撞需要分别检查。用 `aim_support` 可从原始手指权重估算另一只手的落点。将 `frame` 设为 `None` 时不插入关键帧。

`contact_dock.crease` 在局部坐标的三个相邻截面中检测凹槽，局部 +Y 朝内，+Z 朝上。给定局部标记点区域和横向分位，输出同坐标系的接触位置及深度。反射特写可用 `optics_mount.mirror_view` 由实景目标和镜片法线求观察方向。

## 已有绑定上的硬质分件

用 `registered_plates.registered_rgb` 在已注册、接缝分离的 UV 上读取线性 RGB，再按材质证据给出每点的带符号分数。正值区域进入 `laminate`。厚度和倒角用米，最小面积用平方米。它复用 `surface_patches.cut`，在切口插值顶点组和相对形态键，让分件跟随支撑体的骨架和各个形态键数值。仅在独立副本上调用可选的 `fair_base`，它会同步处理基形和全部形态键。对于已经接线的着色输入，使用 `look_response.remap_value` 对连线施加增益与偏移。

接颈处可先用 `skin_guard.transition_guard` 调整相邻骨骼间权重过渡。可选的 `seam_corrective` 仅针对当前姿势新增一个形态键。换姿势时先关掉，再复核接缝。单姿势法线检查不覆盖全时段自相交。

