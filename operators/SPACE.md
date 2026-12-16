# 空间算子实验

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
