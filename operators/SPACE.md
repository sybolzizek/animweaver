# 空间算子实验

## 多机位终渲反馈

使用固定的镜头、帧、灯光、色彩管理、采样种子和分辨率。每个受检部件设置独立的正整数 `pass_index`，各候选保持一致。先保存原装配。身体、服装和发片可用 [dressed_motion](BLENDER-MOTION.md) 生成带动作的候选副本。

Blender 中启用 Cycles，在同一次曝光保存显示用 PNG 和全精度多层 EXR。使用单一视图层，保持合成前后的像素位置一致。

```python
from operators import look_response
look_response.enable_passes(bpy.context.view_layer, review=True)
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(png)
bpy.ops.render.render(write_still=True)
look_response.save_passes(scene, exr, full_precision=True)
```

外部 Python 需要 NumPy、SciPy、OpenCV 和 OpenImageIO。按拍摄意图预先指定目标范围。下例中的 `under` 只适合应连续覆盖的区域，有镂空、纽孔或透视材料时应限制检查蒙版或省略该项。

```python
from operators.surface_edit import review_take
rules = dict(
    skin=dict(index=1, under=2),
    coat=dict(index=2, texture=True, targets=dict(spec_share=(.2, .4))),
    eyes=dict(index=4, limits=dict(occlusion=.03)),
)
takes = {k: {v: (root/f"{k}-{v}.png", root/f"{k}-{v}.exr")
             for v in ("front", "side")} for k in ("source", "candidate")}
review = review_take(takes, rules)
```

首项固定对照。规则可带 `mask`，传入二维布尔数组或按机位命名的数组。各机位须看得到受检部件。检查项包含可见面积损失、阴影、过曝、细节损失、法线变化，以及可选的 UV 各向异性变化。后者用世界位置和 UV 的局部导数估计，缝边或采样不足时需结合网格应变复查。`box` 为图像左上角起算的像素范围，右下界不含。显示亮度和局部对比度取自 PNG，高光占比来自线性光通道。局部阈值是项目可调的筛查标准，不能据此判断角色身份、自然度或未见区域。

1. 查看 `review["gate"]` 下各候选的 `veto` 和 `regressions`。只自动采用 `winner`。把报告以 JSON 交回 Blender。对已选版本的材质调用 `look_response.response_material(material, **gains)`，其中 `gains` 来自 `review["proposal"]` 的对应项。保留原材质。
2. 取 `views = review["reports"][take]`，在这份候选的原帧用 `surface_finish.visible_clearance(cover_copy, views)` 将封闭露肤区域回投到外层。用 `surface_finish.protect_visibility(copy, original, views)` 分别保护被挡与遮挡物的同拓扑网格。它们对已烘焙副本添加可移除的相对形态键，修正限制在相邻采样键之间。保留原物体在依赖图中。若需整层回退，用 `look_ladder.isolate_revisions(pairs, review["occluders"][take])` 暂时切换可见性。
3. 重新渲染这些候选，保留原始对照、相同机位和规则。任何局部否决都会阻止该候选胜出。另查相邻帧、接触和自交，当前曝光的可见性无法证明整段动作都通过。

## 从内层几何重建体表

已有配准的骨面和肌肉时，用 `surface_wrap.wrap_patch` 从内层点集取形。传入静止体表、同坐标的内层采样、顶点遮罩和朝外方向。用 radius 控制支撑范围，blur 控制平滑尺度，padding 表示沿投影方向的厚度。该算子只处理单侧可见区域，先分开手臂和躯干等重叠部件。它不能处理背面、体积碰撞或从一个方向完全看不到的凹面。

返回值为静止位移和稀疏传递矩阵 A。将源点标签或局部位移乘以 A 检查来源，A 的行和已经包含遮罩。使用 `transport_weights` 在同一骨骼顺序下混合新旧绑定，形变响应可由 `layer_slip.layered_modes` 继续处理。与手工截面同时使用时，分开覆盖范围，避免覆盖已经求得的体表。

检查时分别显示骨架、肌肉、未加厚包覆面和最终体表。移除一组内层点并重算可判断来源是否生效，差值大小不代表形状正确。若凹痕在未加厚时就存在，先核对配准、采样间距及相邻肌群的深度过渡。运动检查用 `surface_edit.quality.inspect_surface` 对比同拓扑的首帧与各帧，分区查看 bad_edges 和 bad_triangles。尤其检查腋前和胸外侧，静止时相邻的顶点可能受上臂和躯干不同权重驱动，前伸时出现局部压缩。检查方向变化时需排除整体转动。

## 从胸廓到肩臂的表面形变

先检查静止网格，再比较同骨架、同姿势的抬臂和前伸。胸口已有局部折痕时，先检查躯干权重中孤立的影响区。用 `soft_motion.fit_depth` 在局部坐标中重建基础截面，传入两条严格递增的坐标轴（各至少四个采样）、行对应高度列对应横向的深度表，以及只覆盖目标面的软遮罩。背面、手臂和衣物应排除在胸前遮罩外。该步骤只改变深度，完成后重算法线。

将配准到静止体表的肌肉点、`section_response` 产生的径向场和长度响应、静止厚度（米）、顶点遮罩组成每块肌肉的输入。用 `muscle_volume.muscle_envelope` 合并邻近肌肉的静止厚度和动态响应。静止位移只加一次，动态分量传给 `layer_slip.layered_modes` 后再蒙皮。零权重隔开腋下相邻的胸部和上臂。厚度上限只约束静止位移。

这两个算子按需使用 SciPy。检查胸肌下缘是否出现连续直线、腋下是否夹皱、肩胛前移时胸肌与上臂是否仍相连。静止体积差和随动作变化的位移应分开记录。

## 从脚底接触驱动行走

`footwork` 沿用 stance 的米制、水平地面和静止起止约定。已有骨架动画可直接传入世界空间足底轨迹。新编动作可先给连续的步点与各足段绝对朝向，用 `roll` 从踝、足弓、跖趾关节及相应底点计算踝与三处接触轨迹。它取平面位置及朝向，用 clearance 指定净空。传入的旋转使用局部 X 作为横轴。只有脚掌和趾骨的 MakeHuman 数据可通过 `build_core(..., prepare=...)` 在绑定前调用 `insert_arch`，离线求解也应使用同一份准备函数。

```python
from operators.footwork import support
from operators.stance import balance_fk

# markers 为 T × 2 × 3 × 3，顺序为左右脚，跟、掌、趾，世界 XYZ
plan = support(markers, fps, radius=patch_half_sizes)
ankles[:, :, :2] += plan.shift
transfer, lead = plan.drive(ankles, forward_xy)
# 用 plan.center 给出水平重心初值，按角色比例换算髋位
# evaluate 用 transfer 驱动骨盆侧倾、lead 驱动躯干反扭和对侧摆臂，重算 IK
offset, history = balance_fk(evaluate, plan.hulls, fps)
margin, friction_demand = history[-1]
```

`phases` 移植自 [Crucible foot-lock.js](https://github.com/codepawl/crucible/blob/main/src/foot-lock.js) 的接触段识别与淡入淡出，许可见同目录 Crucible-LICENSE.txt。单轨默认值用于踝轨迹。support 按脚底点使用更严格阈值，radius 为各接触片在世界 XY 的半尺寸。支撑期只校正水平漂移，竖向高度由 roll 或已有动作处理。无接触帧会报告帧号，不适用跳跃。load 是过渡权重，center 是倒立摆预估，均未测量真实足底力。balance_fk 达到迭代上限也会返回，检查最后一轮实际余量。

导出后将蒙皮世界顶点、各底点附近低顶点的布尔遮罩和 plan.active 的单脚切片传给 sole_audit。逐次着地独立统计同一批点的平移、间隙与穿地。足弓变化、趾根权重都会让蒙皮偏离骨骼，尤其要看前掌转到单独趾端支撑时的近景。

## 地面支撑与跨帧平衡（可选 stance）

沿用 full_body.Body 和 body_bind.key_poses。stance 不导入 Blender。只用 hinge、basis、pivot 时依赖 NumPy，接触凸包、pin_chain 和 pressure 用 SciPy，仅 balance 追加 OSQP 1.x。在制作环境安装即可，Blender 可直接读取外部求解好的姿势。

1. 按米、Z 向上、地面 z=0、等间隔采样准备动作。每帧只传有支撑的脚底 XY 接触片给 contact_hull，离地脚传 None。前掌蹬地或脚跟接地时缩小接触片，用 pivot 绕对应世界支点转动踝部。不要把整只脚的旋转永久锁定。支点应从该角色实际鞋底标定。
2. hinge 的 rest 依次是三个关节中心，pole 和 rest_pole 都是弯曲方向向量，flex 为屈曲弧度范围。输出两段绝对旋转，转为 Body 局部旋转时左乘父旋转的逆。先检查返回端点与目标的差，超出链长时调骨盆或步幅。膝盖朝向、髋部折叠和踝角还需分别检查。
3. 每帧用正向运动学算分段质心。points 为 T×N×3，masses 为 N 个正数，response 为各点对根节点水平位移的近似跟随比例，固定脚取零。下面的 evaluate_xy 由调用方在更新骨盆后重跑腿部 IK，并返回分段质心。

```python
from operators.stance import pressure, balance

points = evaluate_xy(offset_xy)
for _ in range(4):
    cop, force, margin = pressure(points, masses, contacts, fps)
    if margin.min() >= 0 and (force[:, 0]**2 + force[:, 1]**2 <= (.7 * force[:, 2])**2).all():
        break
    offset_xy += balance(points, masses, contacts, fps, response=response, friction=.7)
    points = evaluate_xy(offset_xy)
cop, force, margin = pressure(points, masses, contacts, fps)
```

4. pressure 以静止起止的边界差分估计合力和压力中心，margin 为到最近支撑边的有符号距离。非静止截取片段应加前后文。balance 在高度固定的近似下优化整段水平位移、加速度，约束总摩擦和支撑范围。最终以重算后的 margin 和摩擦为准。该模型忽略骨段自身转动惯量，未分配单脚力，不处理腾空、倾斜地面或未输入的负重。
5. pin_chain(body, poses, (upper, lower, tip), targets, influence) 接收已有弯曲姿态，保持末端朝向，影响权重可逐帧变化。返回新姿态与每帧剩余距离。先建立接触，再附着道具，分别检查接近、抓紧、提起三个区间。末端标记贴合不代表每根手指都贴合。更新后重算支撑并检查蒙皮底点。
6. 深蹲同时从正侧观察腹股沟压缩与臀部体积。关节长度正确仍可能夹陷，需按屈髋和外展组合检查蒙皮修形。局部服饰着色用骨骼区域或连通遮罩限定，再按静止高度分带，避免手指沾上裤装颜色。

## 分离骨架、解剖网格和皮肤

1. 动画控制骨、可见骨骼几何、肌肉对象和皮肤分组保存。骨骼几何通常按单骨刚体绑定。配准时用同一关节中心和轴向基准约束两侧骨段。若旋转轴居中但两侧模型各有原点偏移，动画关节点的残差仍可为零。尤其检查腕、掌的坐标原点、手掌旋转方向及锁骨与肩胛的配合。
2. 用 `muscle_volume.joint_clearance(a,b,pose_a,pose_b)` 在整段动作查两侧骨面采样点的最小距离。参数 a、b 是共同静止空间的局部关节面采样，pose 为逐帧从静止到当前的刚体矩阵。返回距离上界，不能直接解释为软骨厚度。三角形交叉另用 `contact_audit`。小间隙也可能伴随穿透。
3. 对跨关节的肌腹使用 `section_response(points, weights, transforms, axis=...)`。设定纤维方向，或以最大主轴近似。分段质心随线性蒙皮预测，弧长比控制横向变化。端点衰减，肌腱可再乘衰减遮罩。单骨刚体运动不应引入收缩。扇形或多头肌可分束求解。该近似未模拟肌力、肌肉间碰撞或主动等长收缩。
4. `skin_response(skin, normals, sources)` 用静止空间近邻将肌肉场传给附近皮肤。sources 的每项为肌肉点、横向位移场和变化曲线。传给 `layer_slip.layered_modes` 处理切向滑移，再用 `moving_panels.correctives` 烘焙到表皮。关闭或移除旧的重叠形变，以同一动作测量逐点差值。修改关节动作或肌肉注册后需重算缓存。皮肤的碰撞缓存可作为 `wardrobe.obstacle` 的输入。

## 人体与衣物分开制作

同一段动作可以同时驱动 Blender 骨架、肌肉截面、皮肤和衣物固定点。下面的输入网格、骨骼和试穿位共用坐标系。动作第一帧允许带旋转和平移。骨骼顺序和权重矩阵的列一一对应。

```python
from operators import body_bind, layer_slip, muscle_volume, soft_motion, wardrobe

palette = body.transforms(poses, bones, glides=slides)
radial, track, length = muscle_volume.section_response(fibres, fibre_weights, palette)
relief, fields = muscle_volume.muscle_envelope(
    vertices, normals, edges, {"bundle": (fibres, radial, track, rest_height, mask)}
)
modes, report = layer_slip.layered_modes(fields, normals, edges, fps=fps) if fields else ({}, {})
xyz = soft_motion.skin(vertices + relief, palette, weights, modes=modes)
tracks = wardrobe.relative_tracks({"collar": palette[:, bones.index(neck)]})

# 以下两行在 Blender 中执行，示例假定骨架世界矩阵为单位矩阵。
body_bind.key_poses(rig, body, poses, glides=slides)
collider = wardrobe.obstacle("skin", xyz, faces)
```

将碰撞体加入布料碰撞集合，向 `wardrobe.dress` 传入同一段的 `tracks`、帧数和集合。外层固定点也可用 `wardrobe.relative_tracks({"trim": wardrobe.surface_socket(cache, piece, u, v)})` 从内层解算结果取得。`stance.pin_chain` 与烘焙接受同一份 `glides`，校正接触后再导出矩阵。每个滑移量都按父骨静止坐标轴表示，已经写入 `Body.shifted` 的静态量不要重复传入。

`Body.transforms` 从骨架静止空间映射到当前骨架空间。若骨架另有世界变换，生成世界坐标碰撞体和固定点之前先左乘对应帧的世界矩阵。数值蒙皮使用线性混合。对使用双四元数、形态键或其他修改器的成品，直接用 `body_bind.guides` 读取 Blender 求值后的世界顶点，避免混合权重处的差异。

- 独立衣装保留 `Pattern` 的二维坐标、试穿位三维网格、缝合关系和少量命名固定点。用 `wardrobe.save_cut(path, pattern, {"waist": ids})` 写入 NPZ。每组索引用焊接前的编号。试穿位依赖尺寸和初始姿态，换体型需要重新适配。
- 在 Blender 里用 `edit_cut(path, name)` 得到可编辑的分片对象。保留拓扑与顶点次序，编辑基础网格、Pattern UV 和命名顶点组。用 `export_cut(ob, new_path)` 导出。每个裁片内部一个顶点只允许一个 UV，缝两边可以不同。顶点组只取是否固定，不能传递混合骨骼权重。
- 单独导出逐帧世界坐标碰撞网格和各固定点组相对于试穿位的 4×4 变换，第一帧为单位矩阵。将旋转中心计入平移。尽量让所有层使用同一个预滚区间、帧率和米制单位。用 `wardrobe.obstacle` 在独立场景重建碰撞体，再用 `native_drape.collision_set` 指定每层接触哪些对象。
- `wardrobe.dress(path, tracks, frames, colliders, **material)` 先焊缝，再在 Blender 中解算。只有命名固定点接受运动输入。弹簧静长取焊接后的三维试穿位，二维坐标用于布纹。需要二维裁片静长驱动收省时使用 `sewn_motion.solve`。输出可作为下一层碰撞缓存。这是逐层单向传递，外层不会把内层压回去。
- `wardrobe.finish(cache, contact=...)` 复用边长松弛，逐帧回报未收敛边和固定冲突。未传接触投影时，平滑和缩边都可能重新产生穿插。最终评估要覆盖厚度、细分和动作极值，检查各层穿插、固定点偏差、边长分位数和最大伸长发生的位置。焊接处退化短边可放大比值，需同时看毫米值。
- 衣襟饰件用 `surface_socket(cache, piece, row, column, span=2, offset=.002)` 得到 T×4×4 世界变换。行列在 0 到 1 之间，局部 X 沿列、Z 朝面法线。跨开襟的扣带应取两侧各自的挂点，分别驱动端点，检查最大间距。悬挂件可用单独动力学。该接口只读衣料表面，不向布料施力。

## 从平面裁片到动态成衣

1. 用 `pattern_cut.section` 在分离后的躯干网格取水平截面范围。它返回包围盒，不能直接当胸围。明确每条平面边的尺寸、松量、肩点和腋下对位点。平面和初始穿着位置使用相同单位。
2. 先用 `fit_boundary(reference, cut, ease=...)` 按绝对长度修正平面缝边。默认保持角点，目标长度短于弦长会报错。允许重裁时可用 `allow_span_change=True`，再按新的端点重建相邻边。`matched_edges` 按弧长与成对的归一化对位点重采样，返回每段原曲线的长度差。采样点数一致不能保证缝长正确，落到最终折线后还要复查。
3. 将四边交给 `panel_grid`，再用 `Pattern.panel` 和 `Pattern.sew` 连接。肩缝处若导向曲线从零速度起步，几排网格容易挤在一起。用 `bridge_rows` 把缝线另一侧相邻排的切向延续到新布片。对位方向必须一致。
4. `sewn_motion.solve` 可分别指定 mass、tension、compression、shear、bending 和 drag，使用 Blender 的材料参数。焊接后用 `transfer_uv` 保留每个面角的平面坐标。需要清理异常位移时可对同一焊接拓扑调用 `relax_sewn`。记录截断前位移，以免导向面掩盖裁片问题。
5. 竖直闭合的衣摆在跨步时可尝试 `shell_clearance(..., local_height=True, redistribute=True)`。分区筛选接触高度，尝试从自由弧段收回增加的周长。用 `circumference_excess(before, after, allowance=...)` 定位仍超出余量的帧和截面。如果膝前伸长且后片仍有余量，检查裁片滑移、开衩和前后片分配。不要把零穿插当成布料可用的充分条件。

## 判断衣服为什么像硬壳

- 先追踪实际参与求解的裁片和缝线。烘焙后的衣身、沿上臂放样的袖管和独立领圈即使相交，也不会在抬臂时跨过袖窿传力。需要这种响应时，用 `tailoring.Pattern.panel` 分别定义平面和穿着位置，将袖山与袖窿的对应弧段重采样到相同点数，保留各自的平面弧长。用 `Pattern.sew` 连到同一件衣身，一起交给 `sewn_motion.solve`。先检查腋下活动量、肩线和前后片松量，再决定固定区域。缝边焊接后的渲染网格要保留面角 UV 和包边附着关系。
- 对周期袖管，把每帧每个截面独立刚性配准到首帧，按袖根、袖中、袖口比较剩余的形状变化。`guided_cloth.drape` 在预测后和每次迭代后都向目标回拉。增加子步或迭代数也会改变软固定的累计效果。避免把导向权重当成面料属性。
- 在接触修正前后比较同一圈网格的折线长度、局部边长和法线。若防穿插大幅拉长了布面，检查版型余量、承力点和切向滑移。伸长是两个处理阶段之间的差值，材料应变另需对照平面裁片。检查衣身与袖根、交领、装饰线时要区分有意埋边与可见穿出。
- 动作可对照头、胸廓、骨盆、腕部的速度峰值与脚底接触区间。双手反复同帧起停时，检查任务是否真的要求两手同步。用实际支撑转移、手指接触和余势设计节拍，再决定片长。

## 从皮下滑动到多层衣物

1. 先在随骨骼运动的静止坐标中构造肌肉位移。把 `{名称: (顶点位移, 逐帧激活)}`、同坐标的单位法线和网格边交给 `layer_slip.layered_modes`，再把返回的模式交给 `moving_panels.correctives`。网格缩放要先换算成米，写回形态键时再转回局部坐标。两次切向扩散和时间响应分别近似筋膜与皮肤，保留法向起伏。用 `mobility` 把附着区渐变到零。报告里的滑移是相邻两层的相对位移，压缩误差只衡量模式截断，不表示解剖精度。
2. 用 `garment_support.articulated_loft` 从胸廓内部、肩关节、肘关节过渡到前臂。袖根由胸廓外向轴定位。直接向上反向延长肱骨会在垂臂时造出尖角。袖口截面沿曲线平行移动，初始方向取胸廓前向。肩转到极端角度时检查截面是否反折。
3. 用 `limb_proxies` 沿关节轴从已变形皮肤取截面。对有骨盆、腿和靴口多个锚点的内衬，先用 `moving_panels.joint_tube` 和 `check_anchors`，再用 `ring_proxies` 在内衬上取球。删去重复的静态裤管。把同一时间范围内的样本交给 `layer_slip.moving_contact`，通过 `guided_cloth.drape(..., swept_contact=callback)` 在每个子步求连续碰撞与摩擦。只对线性运动的球和顶点检查穿越，缺失的靴口、凸起和薄片需要额外支持面。
4. 对竖直闭合、横截面近似星形的袍子，`shell_contact.shell_clearance` 接收帧 × 周向 × 纵向 × XYZ，针对靴子和内衬的实际顶点沿径向扩展。它会保守放宽靠近障碍的布料。检查扩张幅度过大造成的膝部鼓包。前方飘带可用 Blender 内的 `garment_support.front_clearance` 沿负 Y 离开外袍。先计算外层位置，再从同一网格采样滚边、刺绣和飘带。对侧面和背面需先变换到合适的局部方向。
5. 对领口与袖口使用 `shell_contact.section_envelope`。把求值后的皮肤点转回胸廓或手臂局部空间，按高度和周向采样内壁，接触时立即撑开，脱离时逐步回落。领边和包边共用同一组半径。
6. 在求值后的网格上用 `contact_audit.contact_counts(scene, groups, pairs, frames)` 分别复查领口、内衬、靴筒、飘带。groups 将名称映射到对象列表，pairs 为名称对。慢放或倒放可直接传入 `shot_clock.take_samples` 的小数时刻。它临时采用渲染细分等级，再调用 `tailoring.collision_surface`，按原时刻返回相交面片对数。未采样的时刻、着色器置换、运动模糊和未列出的物体对不在检查范围内。运行 Blender 测试 `tests/check_sheltered_contact.py` 核对帧间穿插。`tests/check_garment_shell.py` 检查多层衣物，可选传入 `-- 缓存目录` 复查原始袍面与两条内衬、靴子。

## 滑动关节、软组织与服装

肩带一类可滑动关节先按常规目标预解，再由关节旋转或外部观测给出胸廓局部位移。用 `soft_motion.glide(anchor, center, radii, tangent)` 得到沿椭球的位移，按骨名传给 `Body.shifted(offsets)`，在返回的骨架上重新求解接触目标。烘焙时传给 `body_bind.key_poses(..., glides=...)` 的每根滑动骨都要使用相同的逐帧位移。骨骼需允许局部平移，不能启用骨头骨尾强连接。这里是运动学近似，肩胛骨的表面位置、滑动幅度与转角响应由资产决定。

用 `soft_motion.reshape_section` 在原拓扑上重塑管状截面，指定过渡区保护邻接轮廓。只对单值径向曲面使用，避免把下颌、鬓发或衣领并入颈部截面。转头时单独保护下颌，检查耳后到锁骨、下巴到喉结的压缩。用 `fiber` 定义定向局部起伏，`shortening_field` 复用 pose_fit.bulge 并可传入 surface_edit.tissue.contract。`activation` 从相对缩短量计算激活，`lag` 给出有阻尼的跟随。通过 `moving_panels.correctives` 将各模式和时间权重写到蒙皮前的形态键。形态键近似不等同于有限元肌肉或体积守恒的软组织。

在碰撞体已经包含软组织形变后，用 `moving_panels.sewn_tube` 复用 Pattern 和 sewn_motion.solve 缝合周期裁片。输入顺序为帧、环向、纵向、XYZ。活动领口在胸腔坐标下逐帧采样指定皮肤区域，`ring_clearance` 在各角度求给定高度附近的半径下界，包边和线迹使用同一曲面。另行检查加厚后和表面的相交。`floor_contact` 对自由下摆作平面约束后处理，不能替代摩擦和自碰撞。`delayed_tips` 通过几何节点把局部位移沿毛发从根到尖分配。

跨多个关节的内衬即使和靴子属于同一资产集合，也需要独立绑定。对规则环网格用 `joint_tube` 输入纵向环、周向点、XYZ 和各站的逐帧变换。第一站与靴口对齐，末站与骨盆对齐，中间站跟随膝和大腿。用 `check_anchors` 检查两端中心相对对应骨骼的最大偏移。端点通过后仍需检查环半径、转折和外裙间距。数值回归见 tests/test_soft_motion.py，滑动关节的 Blender 对照见 tests/check_full_body.py。

## 全身姿态、颈肩与服饰

在中立位 FK 骨架上用 `body_bind.from_rig(rig, active)` 建立求解器。也可以把 `mh_core.read_core` 的骨架字典直接交给 `full_body.Body`。选入唯一根骨，未选的中间骨继承上游变换。所有目标及旋转轴使用骨架静置坐标。姿态数组第 0 行是根平移，其余各行按 `body.names` 排列，使用弧度旋转向量。位置单位与输入一致。

每帧向 `body.solve` 同时传入手腕、肘部或膝部等位置 Goal 和胸、头的方向 Goal。用两条不平行的方向固定朝向及滚转。用 `plant` 生成接触点和两条方向约束。可传入 `masses=[(bone, rest_point, mass), ...]` 和沿边界排序的凸支撑多边形 `support`，约束加权质心的 XY 投影。这是准静态近似，不能推断地面反力。用 `coordinate` 分配脊柱及颈链转动，用 `shoulder_girdle` 关联上臂与锁骨、肩部骨骼。左右侧分别指定向外方向。系数是软约束，不能替代肌肉模拟。

`limits` 以骨名为键，值为三轴下限和上限，根平移使用 None。给出倾向姿态 preferred 选择屈膝和肘弯方向，用上一帧 previous 和 memory 提供连续性。权重乘在残差上，距离和方向的量纲不同。检查报告中的各目标残差、饱和轴和支撑余量，尤其注意不可达目标。用 `body_bind.key_poses` 写入无约束、无活动动作的中立 FK 骨架。

在写入动作前用 `Skin(body_mesh, rig, bones).transfer(layer, reach=...)` 沿最近三角形传递蒙皮权重。可限制骨名，防止衣襟靠近手臂时绑定到错误的关节。跨颈部的连续网格用 `bind_section` 沿世界坐标轴指定关节过渡区间，硬件用 `costume_bind.attach`。同一个物体避免同时骨骼父级和蒙皮。用 `guides` 采集逐帧世界坐标，传给 `native_drape.simulate` 或 `sewn_motion.solve`。后者要求首帧与裁片初始位置相同。

权重一致不能保证衣层内外次序。外层低模在细分和加厚前可用 `garment_motion.clear_layer(points, faces, directions, obstacles, frames, gap=..., reach=...)`。输入逐帧世界空间坐标、三角形或四边形、向外方向和内层对象。max_change 为每帧允许的抬升量变化，slope 限制沿首帧网格边的抬升梯度。返回新坐标及逐帧相交三角对数。投射范围应覆盖初始穿插且避开无关表面。严格模式遇到剩余相交会报错。封闭曲面完全包裹、错误的外向方向、后续加厚引入的接触仍需检查。将输出转换为目标网格局部坐标后再烘焙，不要叠用原蒙皮。

回归见 `tests/test_full_body.py` 和 Blender 后台执行的 `tests/check_full_body.py`。检查脚部时同时测量骨骼锚点和最终鞋底顶点。检查领口时在动作峰值与过渡帧对求值后的衣片做三角相交检查。

在仓库根目录用 Python 导入 operators.freeform.Cage 和 operators.space。求解和流线只用 NumPy。surface 另需 scikit-image，mesh_field 另需 trimesh、rtree 与 scipy。按需安装，未增加主包依赖。

fit_views(cage, vertices, views) 更新 cage.delta 并返回含正则项的损失历史。每个视角提供 3×4 camera，齐次投影深度为正。outline 为 N×2 点集，仅约束外凸包。landmarks 为顶点索引和对应二维坐标组成的二元组。保持各视角坐标量级接近，避免像素尺度主导正则项。相机、可见性和点对应由调用者提供。建议在变形前保存原网格，变形后检查翻面和自交。

combine 支持 union、cut、intersect 和光滑半径。surface 使用三维采样和 marching cubes，边界必须包住物体。mesh_field 只接受定向封闭实体，内负外正。flow 使用定步长中点积分，输入有向向量场，零方向报错。

tests/check_space.py 可在 PYTHONPATH 包含仓库根时运行。tests/space_study.py 接收新输出目录。首次 freeform-02 用 curvature=False 的旧正则，53 度留出误差下降 84.4%，未通过 90% 目标。后续默认启用二阶差分正则，独立点集检查通过。原样片未重跑。

## 方向场、分布与层级曲线

operators.distribution 只依赖 NumPy。scatter(v,f,n,density,seed) 按三角形面积乘面密度采样，返回位置、原面编号和重心权重。directions(sites,vectors,radius) 在采样空间中做高斯加权，返回单位向量场，反向抵消为零会报错。trace(roots,field,length,steps,project) 以归一化进度 t 调用 field(p,t)，中点积分后可用 project(p,t) 约束位置。

branch(paths,count,spread,seed,shorten,wave,twist,envelope) 沿平行移动标架生成子曲线。envelope 控制沿程扩散，twist 为总扭转弧度。两次展开返回的索引可用 parent[idx] 追溯主曲线。偏移后的子根需要单独贴合表面。

微分碎盖实验在两组流向分开的地方出现露底。可在交界带采样探针，调用 coverage(probes,paths,radius) 检查到最近曲线管的有符号距离，正数表示未覆盖。半径为标量或每条路径一个值。适合检查主导向和次级导向，复杂度为探针数乘线段数。检查抬起的曲线时应在预期体积内分层采样，头皮距离不能代表镜头可见性。分区可另设连续的底层流线跨越交界，再让上层分流。

### 分层与空间约束

- multiscale(v, f, layers, seed) 依次产出各层的位置、面索引和重心权重。layers 是 (数量, 面密度) 列表，各层独立随机流，在累计面质量上分层抽样。它不保证点间最小距离。
- interact(paths, spacing, reach, cohesion, repel, iterations, mobility) 需要 SciPy。相同进度的邻点在 spacing 内排斥，在 spacing 到 reach 之间吸引。mobility 可按曲线或进度广播到 N×K。根点固定，不处理不同进度间的线段碰撞。
- constrain(paths, distance_normal, lower, upper, pin=True, iterations=2) 接收展平坐标并回调得到有符号距离及外法向。上下限可广播到 N×K。默认锁根。非精确距离场多次投影后仍可能有误差。
- 推荐先对主曲线做邻域松弛再投影，随后展开子曲线。子曲线不自动继承距离约束，严格边界可分批再次投影。tests/layered_crop.py 为依赖本地实验资产的三层示例。

### 聚束与局部扰动

clump(paths, guides, parent, strength) 依据父索引向导向曲线插值，强度在 0 到 1 之间，可按路径与进度广播。根部固定。输入须有相同采样数，长度不同的路径先按弧长重采样。分层聚束可按主导向、子导向、细丝顺序应用。

perturb(paths, amplitude, frequency, seed=0, envelope=1., axis=None) 在平行移动标架的两条横轴上叠加正弦波。amplitude 为双轴振幅，frequency 为每条路径的周期数列表，axis 指定初始横轴，不能平行于起始切线。根点固定，建议用渐起包络避免根部突变。

tests/material_studies.py 展示羽片聚束、地形分层采样与多股反向捻合。草地样片中极浅景深遮蔽形态，后续检查密集场景时先输出无景深结构视图，按主体最近和最远距离设置焦域，单个焦点无法保证整簇清晰。聚束与扰动不保证互不穿透。

### 开放曲面

freeform.sheet(grid) 接收 M×N×3 坐标，返回顶点、开放四边面和按网格索引归一化的逐顶点 UV。适合羽片、裙摆、旗帜等连续表面。按镜头尺寸选择细节，先用曲面表现轮廓、弧度与大褶皱，条纹和细节交给材质，近景需要单丝轮廓时再加曲线。tests/sheet_study.py 采用静态造型，布面高光较硬，普通织物宜降低金属度、提高粗糙度。该算子不求解布料动力学。

### 动态阵列与发光预演

tests/storm_study.py 用程序曲线与截面构造主体，飘带用 sheet 固定拓扑配合形态键，晶体轨迹与弧光端点共用时间函数。弧光采用短时可见的独立网格，快速移动时会与端点产生偏差。近景宜对端点逐帧采样，并将随机扰动限制在路径内部。模型的动态照明应在三维场景中制作。

operators/glow_export.py 接收从 0001.png 开始的连续帧目录、目标 MP4、帧数，以及可选 --fps 和 --threshold。依赖 FFmpeg。对显示空间 RGB 分通道提取高光并组合两级模糊，不恢复高动态范围。保留原始帧用于后续调色。

### 截面插值与静态角色

freeform.profile(knots, coordinates) 每行给出递增位置和一个或多个截面属性。分段单调三次插值，转折点斜率归零，区间外保持端值。可同时控制截面宽、前后深度、中心偏移。它不保证相邻独立曲面接合。

tests/jade_study.py 暴露的限制：独立扫掠的领边会陷入胸前，腰饰与袍片也会互穿。应沿最终衣片边界采样并使用局部法线偏移，开口的袖口应保留内壁，避免封盖。均匀排列的亮发束会产生硬质沟槽。眼睑边界与眼球球面需共享坐标，独立的虹膜薄片在侧视会突出。检查正交全身照时注意地平线是否切过躯干。

### 贴面与叠层

freeform.offset_sheet(grid, distance) 沿网格参数方向叉积得到的法向偏移，交换轴会反向。sample_sheet(grid, uv) 对 [0,1] 内坐标双线性取样，可用于沿曲面生成镶边。pleat(grid, phase, amplitude, sharpness) 根据相位和振幅场偏移出褶皱。相位应随受力区变化，等间隔周期波在袖管上容易像压纹。

tests/drape_study.py 的内襟与外袍使用不同的包裹角度，直接叠加导致胸前穿插。先将有重叠的各片按相同空间截面和角度重新取样，再调用 separate_layers(layers, normals, gap)，输入从内到外排列，gap 需包含布厚和镶边，最后在修正后的表面取样细节。仅对齐处保证给定方向的点间距，无法直接用于不同参数域，也不检测三角形碰撞。该样片保留问题以便比较。

### 裁片和缝合

operators.tailoring.Pattern.panel(name, flat, placed, flip=False) 注册对应的二维 XY 与三维 XYZ 网格并返回顶点索引矩阵。裁片由调用者绘制，须保持相同拓扑。用 sew(a[-1], b[0], reverse=True) 配对等采样数的边，按走向决定是否反向。不要在已有面边上再添加缝线。arrays() 返回二维静止形状（补零 Z）、三维初始位置、面、缝线和局部 UV。

在 Blender 内执行 ob, mod = pattern.cloth(name, pins)，pins 是顶点索引到固定权重的映射。Pattern 形态键供 rest_shape_key 读取，权重必须为零，否则解算会从展开图起步。查看平面时先禁用布料修改器并把 Pattern 权重改为 1，重算前还原。检查首帧与 placed 相同，再逐帧评估。外部碰撞物体由调用者设置。tests/cloth_check.py 在 Blender 后台验证起始位置和实际缝距。

在 join 前先统计真实缝距，尤其关注肩点与固定边。两侧都完全固定且相隔的顶点无法靠弹簧贴合。join(positions) 按配对关系平均并焊接顶点，仅用于定型，不能视作模拟收敛。保留未焊接工程。tests/loom_study.py 采用八片网格和静态衣架。腰带和滚边在定型后添加，细金线在高曲率区可能中断，后续宜用面内 UV 材质或共拓扑边带。

### 织物材质

operators.textile.textile 接收 H×W×3 数组和底色、织纹、金属线三组线性 RGB。R 为提花，G 为金属线，B 为细纹高度，按 UV 采样并打包到 Blender。纹样会同步影响粗糙度和法线。tests/brocade_study.py 在已定型衣片上测试，外搭未模拟。归一化 UV 会随裁片宽度拉伸，窄边和宽带不要直接复用同一重复率。优先按裁片展开长度确定纹样尺度，局部强调领口和肩部，检查侧光时是否抢过轮廓。

### 矢量纹样和多层装配

用 operators/weave-maps.mjs 的 weaveMaps([提花SVG,金线SVG,细纹SVG],宽,高) 生成行序适配 Blender 的连续 RGB 字节。输入自包含白底纹样遮罩（白色代表覆盖，透明或黑色代表空白），空通道可传 null。将结果写入 .rgb 文件，再用 operators.textile.vector_textile(name,文件,宽,高,底色,提花色,金线色) 创建材质并内嵌贴图。参考 tests/cloud_maps.mjs。注意图案的长宽比与裁片实际展开比例，主次花型宜分别绘制。

operators.tailoring.static_layer(objects) 从当前已求值网格建立单向碰撞代理集合。settle(ob,modifier,group,frames) 逐帧求解外层并生成静态副本。原物体由调用者决定是否隐藏。内层不会被外层带动。使用前检查初始相交，尽量采用闭合的简化碰撞体。准备模拟时需考虑布片厚度的一半、细分改变的轮廓和固定点间隙。

tests/cloud_drape.py 记录了一次失败边界。外搭肩带与内层的距离中位数只有约 4 毫米，双肩仍出现穿插。定型后用 crossing_faces(外层,内层) 返回世界坐标下求值后的相交面索引对，索引属于最终网格。均值、中位数或单次模拟完成均不能证明衣片未穿透。此方法只查相交，不检测完全包在内部的独立部件。

### 静态定型后的接触修正

fit_layer(outer, reference, obstacles, gap=..., reach=..., passes=..., relax=...) 接收冻结的外层、同拓扑初始网格及内层网格列表，在独立副本上修正。初始网格的法线必须指向衣物外侧。gap 为世界单位的控制网格间距，计入加厚与细分预留量。reach 必须足以从外侧找到接触面，又不能跨越无关障碍物。例见 tests/contact_study.py。

collision_surface 快照求值后的世界空间 BVH。contact_project 从外侧射向内层，斜面再按最近点补偿。松弛时沿边界链平滑相对初始版型的位移，减小轮廓收缩和折返。保留原始裁片和 UV。返回前检查最终修改器结果是否与障碍物相交或自交；失败抛出异常并移除副本。检查采用当前视口求值，需让细分等级与渲染一致。返回后由调用方隐藏原模型。此操作不是逐帧碰撞求解，也不保证封闭体内部的完全包埋能被发现。

### 硬质附件材质

operators.finish.finish 为 Blender 刚性零件建立物体空间的底色、粗糙度、微表面和可选次表面散射。colors 是位置与线性 RGB 的序列，rough 控制反光范围，scale 与 grain 分别控制色块和微纹频率。按物体局部单位校准。变形布料沿用 UV 材质。

tests/clasp_study.py 对照 A 原始、B 替换材质、C 替换镶座和缝线。相同灯光下，玉石色带和皮革颗粒改善局部观感，决定中景辨识度的仍是扣头截面、包边与凹槽。均匀噪声会令金属产生随机污斑，优先按工艺与接触分配磨损。小件特写与中景需同时检查，导出使用独立绝对目录以免相对路径落入原工程。

### Geometry-aware finish (operators.surface_fields)

Use a final single-user mesh with outward winding. Update the view layer after transforms.

```python
from operators import surface_fields as sf
signals = sf.bake(obj, lambda f: {
    "edge": sf.field_range(f["ridge"], 2, 20) * (1 - f["occlusion"]),
    "joint": sf.field_range(f["contact_distance"], .03, .002),
}, neighbors=[other], radius=.08)
sf.layer(material, "aw_edge", roughness=.24, scale=18)
sf.layer(material, "aw_joint", color=(.08,.035,.015), roughness=.62)
```

Distances use world units and curvature inverse units. Contact is unsigned proximity, including across thin walls. Occlusion uses local hemisphere rays. For normal-ray thickness gate on thickness_valid and use a consistently wound closed shell. Use snapshot and surface_tree for mirrored objects. Without neighbors contact_distance is infinite. Use field_range before publishing. feature_angle in radians enables shortest mesh-edge distances to boundaries and creases. rest supplies matching world positions for mean relative edge strain. samples=0 skips probes. Attributes interpolate at vertex resolution. Recompute for changing contact or deformation. Separate contacts from broad discoloration to avoid uniformly coating narrow gaps. See tests/censer_study.py and tests/check_surface_fields.py.

### Surface transport (operators.surface_transport)

Use scalar amounts per vertex. Multiply an input density by vertex area before transport, divide deposited amounts by area for shading.

```python
from operators.surface_transport import Surface
net = Surface(*sf.snapshot(obj))
result = net.runoff(source_density * net.area, gravity=(0,0,-1), retention=absorption, permeability=porosity)
halo = net.diffuse(result["deposit"], 12, permeability=porosity)
sf.publish(obj, {"stain": sf.field_range(halo/net.area, 0, saturation)})
```

Runoff takes a single downhill pass in descending potential order. Optional vertex height overrides gravity. Greater power concentrates flux on steep edges. Retention is a nonnegative decay coefficient per distance. Deposit plus pooled conserves input. Throughput counts passing material at each vertex and is not additive across vertices. Flat sinks keep their load. Zero permeability blocks incident edges. Diffusion exchanges mass along edges with an area-based stability limit. Uniform scaling of permeability cancels in the normalized weights. Use shared topology for connected regions, split vertices for barriers. Grid orientation and resolution affect paths and diffusion steps. For less periodic marks vary source spacing and activity independently of decorative repetition. See tests/jar_study.py and tests/check_surface_transport.py.

### Signed material relief (operators.surface_relief)

Use displace(points, triangles, loss=depth, gain=thickness) for arrays or shape(obj, loss=depth, gain=thickness) for a Blender Basis and editable relative Relief key. Inputs are nonnegative world distances, scalar or per vertex. Supply mask in [0,1], limit for maximum absolute offset, and optionally a world direction or per-vertex directions instead of area-weighted normals. For surface transport, convert deposited amounts to thickness via vertex area and material density. The returned offset and limited fields report applied signed displacement and absolute reduction. Local backtracking preserves the minimum projected triangle area ratio at the final position, not global self-intersection safety. Use a resolved single-user mesh, sample sufficiently densely, and keep sub-edge detail in the shader. Displacement cannot detach chips or create holes. Compare identical shaders with the key at zero and one. See tests/dial_study.py and tests/check_surface_relief.py.

### Detachable patches (operators.surface_patches)

cut(points, triangles, field, level) clips an oriented triangle mesh by a vertex field and returns edge-connected patches. patch.sample(values) interpolates numeric source point data at shared cut vertices. Split UV seams first if needed. skin(patch.points, patch.faces, thickness, gap=0) returns positions, triangles and outer/inner/rim IDs 0/1/2. Both skins share point order, so duplicate sampled data. bend(vertices, origin, direction, normal, radius) curls the positive tangent half around a cylindrical hinge. Keep all coordinates in one space. No adhesion, collision or fracture dynamics. Check for intersections and pinched boundaries. For complementary fragments use opposite signs of the same field, avoid exact zero plateaus, vary lost material locally instead of uniformly shrinking every shard. A constant clearance can look like a machined outline. See tests/enamel_study.py and tests/check_surface_patches.py.

### Curved panels (operators.surface_panels)

panels(u,v,surface,thickness=...,trim=...,relief=...,reverse=False) composes cutting, solid skins and relief on a chart. surface(u,v,h) maps flat coordinates and height to N by 3 points. Use unit-length height directions for world distances. Supply reverse=True when the height vector opposes the chart cross product. The returned UV rows follow vertices, including interpolated boundary points. Chart folding and mutual clearance are not solved automatically.

For overlapping rows, use one common support chart and measure the lowest inner face against the highest backing at the same surface coordinate. Include backing thickness in the offset. Leave explicit gaps between independent overlays and test adjacent pairs with BVH before adding trim. Zero triangle overlaps alone cannot prove support, clearance or absence of containment. Use chart-based shader coordinates or curves for ornamental lines narrower than several mesh samples. The mantle study demonstrates construction, not collision-free fitting. Run tests/check_surface_panels.py standalone or in Blender with the study open and a trailing -- to print contact counts.

### Ordered assembly on a common support (operators.surface_stack)

Stack(points, triangles, directions) accepts outward triangles and normalizes per-vertex lift directions. Add layers inside out with stack.add(face_mask, thickness, clearance=gap, slope=rise_per_length, max_gap=limit). Thickness and clearance are scalars or full vertex arrays. Each inner surface clears the current top envelope. Optional slope bounds differences of the inner height along support edges. A smaller slope bridges farther. max_gap rejects excess lift without committing the layer. Layer.indices maps both skins to support vertices. Layer.support identifies previous owners (-1 for bare support). Check layer.gap at corners and cuffs, not only the mean. Use shell_topology for matching skin indices.

Heights are ray distances, not Euclidean clearance. Coincident footprint boundaries conservatively share the highest vertex. Use a common tessellation with enough samples across overlap regions. Inspect folds, containment and triangle intersections independently in world space after deformation. This is static assembly, not arbitrary mesh collision response. See tests/bracer_study.py and tests/check_surface_stack.py (optional Blender file inspection with trailing --).

### Mixed rigid and soft costume binding

operators.costume_bind.attach preserves the current world transform when attaching independent pieces or collection instances to standard bones. Update the view layer before reading transforms, use a rest pose and apply parent or constraint transforms first. bind normalizes caller-provided bone weights and inserts a dual-quaternion armature before finishing modifiers. Preserve simulated movement separately via blender_motion.bake_deformation_motion.

A shell assembled in isolation does not reserve space for clothes. Test the rest pose and motion extrema against evaluated clothing with garment_contacts(garment, accept). The callback selects evaluated collection instances by parent and part. Results are triangle contact counts, not penetration depths. They do not detect containment. If hits persist at rest, fit against the actual sleeve surface, move the cuff opening to the termination of the vambrace, or build a hidden close-fitting undersleeve. Avoid increasing dynamic offsets to compensate for a static size mismatch. Use independent pivots for shoulder caps that need to clear raised arms. Test hard-soft contacts before adding ornament. Inspect long scarf motion against the animated skirt with collision enabled for close shots. See tests/check_wayfarer.py for a contact report, not a pass criterion.
### Skeletal assets and moving supports

mh_core.read_core loads the MakeHuman core body group, additive target files, default.mhskel marker coordinates and default_weights.mhw. Pass pairs of target filenames and coefficients. build_core creates a Blender armature with default Blender roll, not the native MakeHuman rotation planes. Use pose_fit.pose_delta for armature-rest quaternion edits. Do not copy native Euler channels directly. The MakeHuman shoulder01 bone approximates shoulder girdle motion. pose_fit.bulge is a corrective displacement driven by authored flexion, not a muscle or force solver.

For accessories, gather motion samples in the moving local frame. radial_envelope is a conservative broad estimate. Do not use a large global floor to hide collisions. Query corresponding body surface radii for all poses, then use clearance_band to check both minimum clearance and maximum stand-off. Where excess is positive, split the support, add a moving pivot or model the spacer rather than increasing clearance. Audit sampled distances alongside BVH intersections. test case tests/kinetic_study.py deliberately retained as one-pass output, substantial gaps remain. Test script tests/check_kinetic.py reports shell contacts, excluding trim.

### Guided cloth and animated colliders

operators.guided_cloth.drape takes world-space animated grids (frames, rows, columns, XYZ). Wrap the last index for closed hems. Set anchors to 1 only on supported seams. Use moving capsule proxies first for broad collisions. For tighter clearances, use contact=mesh_contact(collider_samples, triangles, directions, gap=..., reach=...) with one consistent outward direction per cloth vertex or a time-dependent callback. It interpolates the collider between frames, rebuilds its BVH, projects cloth vertices after each substep, and reports incompatible hard pins. Solve innermost layers first and pass their animated surface to the next layer. For deep folds restrict each query to the relevant surface region, since rays can reach unrelated body parts. Sample evaluated triangles after smoothing and solidifying. Check attachment drift, edge stretch and intersections separately. Use capture on an identity-transform mesh for world samples.

Limitations include no self collision, no triangle-level continuous collision, no Coulomb friction, no feedback to the skeleton, and no measured material constants. High guide following can hide inertia. Hard pins near the pelvis or under the shoulder shell can begin inside the body even at rest. The one-pass Gale sample used capsules only. Its intersections motivated mesh_contact and tests/check_guided_cloth.py. The planar regression is not proof of garment clearance.

### Native garment contacts

operators.native_drape.simulate uses a temporary Blender Cloth solve with moving anchor samples. Inputs are in world space. collision_set adds native collision modifiers to the supplied objects and creates a linked scene collection. Use disposable collider copies if the scene must be preserved. Save the returned samples with guided_cloth.capture. The output is an animated mesh, not a persistent native simulation cache.

For garments cut from flat panels, build a tailoring.Pattern with panel() and sew(). Preserve the flat pattern lengths when posing the panels. Pass that pattern, world positions [time, pattern.count, 3], pin weights [pattern.count] and a collision collection to sewn_motion.solve. Frame zero of the guide array is the placed pattern at scene.frame_start. Allocate preroll in the scene frame range. Pin motion drives Blender shape keys while the flat rest key drives cloth springs. The returned tuple contains welded positions, quad faces and an original-to-welded vertex index. Apply the index to each panel's original grid before sampling moving trims. For a closed band omit the duplicated seam column when using sample_grid with wrap=True. Bake the result with guided_cloth.capture on a clean mesh. See tests/check_sewn_motion.py for a standalone Blender run.

For an inset shoulder, armhole.dome eases a proximal ring into a specified ellipsoid and preserves the distal simulation. Inspect the cap under arm elevation and rotation. It cannot replace sewing a sleeve to a measured armscye. socket_fit.fit_keys tucks a flared scan base in local coordinates and applies the same displacement to every shape key. Place the start plane below the jaw. For a rigid prop, contact_chains.fit_contacts fits one common base and several joint rotations to prop-local targets with SciPy. Use the resulting transform for both the arm reach and the prop. Check final skinned finger gaps and penetration separately. A small wrist residual cannot establish contact.

For a skirt, fit initial anchor rows to the actual hip before simulation. Use outward with face samples when vertex-only corrections skip narrow features. Solve outer ribbons after the skirt. Limit ray reach by the expected local clearance. Projecting across a fold or onto a passing finger can produce a large artificial stretch. Keep hand and forearm geometry in separate regions for directed projection. For the hand use a moving two-sided collider with continuous sampling rather than treating it as part of the sleeve support. Use relax_contact with rest points and a short-range projector to monitor remaining edge strain and pin conflicts. This helper does not guarantee feasibility. tests/check_native_drape.py covers a moving pin row, gravity, floor clearance, projection, edge relaxation and incompatible pins.

The one-pass Tide study uses the Gale rig and motion, replacement split sleeves, native cloth and directed corrections. Compare evaluated intersections, not just solver output. Its ribbon stress and finger contacts were measured before relax_contact was introduced. Tests/check_tide.py reuses the Gale reports in memory. tests/locate_tide.py attributes affected polygons approximately by dominant weight of the first vertex.

### Face surfaces and hand-prop transfer

operators.mh_surface.core_points reconstructs MakeHuman helper vertices with the exact same targets as the body. transfer checks the OBJ loop order before assigning UVs. fit_proxy uses core .mhclo vertex correspondence, including direct indices, barycentric rows and XYZ offsets. Keep head proxies in head-local space. Check iris/sclera coverage in the intended camera and do not assume a generic texture carries identity or expression. Use the body mesh's actual face region to allocate a skin material separately from gloves and underlayers.

operators.grip_ik.reach solves an oriented two-bone target using an elbow pole. Compute all inputs in the same parent axes. Solve the wrist position from a prop-local handle and a palm frame. Test contact separately from wrist tracking. Use contact_travel on evaluated pad vertices in prop space, withdraw the open wrist if it starts inside, then safe_curl on each digit with its own closing path. A missing support ray does not imply contact. Sample motion between frames for rapid approaches. Ray probes are local and cannot guarantee global clearance or opposing thumb pressure. tests/check_grip_ik.py covers synthetic contact. tests/unveil_study.py used authored grip offsets prior to the new curl helpers and has digit penetration recorded by tests/check_unveil.py.

## Prop contact
Use GripProbe on evaluated prop geometry including relief and rim. Update the view
layer after changing pose bones. Supply a rigid reference transform in metre
units and rebuild the probe when that transform changes. Sample digit_gaps
after skinning. Pass the unrounded values to opposing_contact before claiming
a pinch. A failed test means at least one side is missing. A pass still needs
opposing surface normals and a separate triangle intersection check. Stable
wrist motion alone says nothing about the thumb. See tests/check_grip_pads.py
and tests/check_unveil.py. For transparent cornea overlays use split_overlay
on the UV layer before assigning the reflection film to avoid hiding the iris.

For portrait exports inspect the unclothed mesh with a matte override at 0, 35
and 90 degrees. Compare the glabella, nose tip, lip and chin offsets before
adding detail. Paired narrow furrows can read as engraved lines in profile.
Use portrait_relief.coverage_gaps on the intended scalp (exclude the part)
and roots in the same space before generating child hairs. Sample across the
crown and occiput. Check beard roots against a face-only region: frontal
ray casts can land on the neck below the mandibular edge. Inspect the bare
jaw from below as well as the shaded portrait.
