# 穿着参考装配

模拟网格、精修层与最终接触检查见 [表面精修](SURFACE-FINISH.md)。

## 可选的 FreeSewing Simon 长袖纸样

在 operators/freesewing 下执行 `npm ci --ignore-scripts`，需要 Node 20+。Python 使用 NumPy 和 SciPy。采用 [FreeSewing](https://codeberg.org/freesewing/freesewing) 的 @freesewing/simon 4.10.2（Joost De Cock，MIT），按锁文件安装，不随算子复制上游实现。分发含依赖的包时保留上游版权和许可声明。[纸样商用说明](https://freesewing.eu/docs/about/faq/commercial-use/)。

沿用下文 sleeved_cut 的骨点约定。输入直立、手臂分开的对称人体，四个高度由调用方按人物标记，以米计。围度取截面凸包，肩端和臂围为估计值。也可直接提供 Simon 的 13 项净体尺寸（毫米，肩斜用度）。

```python
from operators import simon_cut, wardrobe, sewn_project

m = simon_cut.measurements(rest_skin, bones, waist=waist_z, hips=hips_z,
                           armpit=pit_z, bust=chest_z)
draft = simon_cut.draft(m, {"lengthBonus": .08}, svg=True)
pattern, sockets = simon_cut.block(rest_skin, bones, draft)
wardrobe.save_cut(path, pattern, sockets)
cache, faces, index = sewn_project.solve(pattern, rest_skin, motion, triangles,
                                        sockets, fit_rest=True)
```

draft["svg"] 是 Simon 完整纸样。三维转换读取排版前净缝线，限直下摆、无背省、无箱褶。后过肩合片，门襟中心闭合，袖克夫长度并入袖片。领、门襟、克夫外观由现有三维工艺另做，未模拟独立开合、袖褶和衬布。升级上游后运行 tests.test_simon_cut 核对路径及单位。

fit_rest 在第一帧前以纸样边和对角线松弛，再绑定运动导引。近似顶点接触不能保证无自交。Blender 的 native_drape.resettle 会把传入形体当作静止形状，须在细分前后按相同采样数比较袖山周长和纸样长度，另查成衣边长相对 UV 米制边长的分布。接缝配对成功与人体无穿插都不能证明成衣没有过度拉伸。

双臂持物、手指和护持动作见 [手部装配](HAND_REACH.md)。

在仓库中运行 `node media-tools/reference-materials/reference-materials.mjs wear inputs.json new-wear`。安装 CLI 后用 `animweaver wear inputs.json new-wear`。命令保留输入，输出 Wear.blend、支撑面采样、材质图、前后区域、动作权重和可选镜片观测。默认保留原场景中的对象，叠穿旧衣的场景应在新工程关闭旧层。不会改动源身体，也不会自动替换镜头。

输入 JSON 使用相对于文件自身的路径。完整范例在 productions/Rain/Johnny/Studies/Mantle/inputs.json。仅复用前后片时可省略 detail、optics、archive、observations。
 
- body 填 Blender 文件，surface 填静止姿态的肩颈网格名。要求与 core 下 MakeHuman base.obj 的身体索引一致，保留局部原点，Z 向上，正面朝 -Y。rig 填同一局部空间里的原生人像骨架名。按 Torso、Neck 骨骼测量相对单位、读取动作。已有角色应按此约定另存适配层。
- 当前自动识别范围是 tone 为 dark 的深色无袖外层。front 和 back 各填 image 和 crop。crop 是原图中紧贴衣服的左、上、右、下像素边界，含完整肩带。不要在样片里绘制网格坐标。detail 可填同款衣服的大图裁区，利用 OpenCV DIS 双向检查局部细节。只有明确看见封闭亮色长形挂件的一面才设 hardware 为 true。印字也可能被误判。
- 核对 *-mask.png 和 agreement.png。前后片通过同一肩缝，侧面开口未做整圈缝合，五金与布面共用驱动，无吊牌摆动。肩部绑定从原颈部动作估计，肌肉截面响应只是一种体积近似。没有布料自碰撞或独立肌群求解。不要把贴图中可见缝线当成真实接缝。
- optics 可选，要求一对深色镜片的正面近照，至少一侧边界完整。paired_optics 从一侧提取凸包并拟合双侧反射，optics_mount.mount 使用人像归档的眼距、耳区及面部包络装配。遮挡部分为估计。wear 只导出 optics.npz，镜架装配按镜头单独调用。

### 佩戴检查和裸臂细节

在骨架 REST 状态调用 `optics_mount.mount(file, archive, rig, glass, alloy, surface=joined)`，用已接颈的人脸做镜片扫掠、鼻侧承托和耳廓避让。省略 surface 时回退到归档网格。面向 -Y、Z 向上，瞳距按 64 mm 折算。安装后用 `blender -b study.blend --python-exit-code 1 -P tests/check_optics_contact.py -- "皮肤对象名" 35 60 80 95` 检查实际姿态。测量的是渲染部件网格顶点到皮肤的最短有符号距离，不能代替侧面检查，也不代表镜腿已模拟受力。

裸臂用 `limb_detail.capture(scan, core, targets, side, source)`。source 为沿上臂轴紧裁的正面 PIL 图像，肩朝上，需要连续可分割的肤色。第二个返回值为中灰基准的 RGB 细节图，存成 PNG。Blender 中调用 `limb_finish.bind(surface, material_index, field, image, cage=body)`，其中 field 为第一个返回值，image 为图片路径。cage 必须是焊接前同拓扑、同静止位置和相同细分级别的网格。局部曲率形态键会放大原网格已有起伏，不能推断缺失肌群。照片在侧面渐隐，注意检查纹身拉伸和光照残留。
- 二次装配时使用 wear_bind.socket_binding 恢复连续网格的形变组，ShoulderTrack 同时驱动皮肤、外层和接触代理。连续副本不携带原脸的表情形态键。limb_register 用原始人体和目标骨向恢复肢体截面，limb_shell 用多视角图构建可拆卸的表层。未观察到的背面、关节内部需要更多参考。


## Section-based structured garments

Use operators.section_wear with an upright, isolated torso point cloud in metres, Z up, front -Y. measure(points, levels, band) takes named heights and returns convex girths and section bounds. Pass a sequence of Course records to draft(form, courses, panels=..., columns=...). Each course spans two levels or ends at a numeric height. ease is additive radial clearance in metres. flare(row_fraction, azimuth) adds radial fullness. edge(azimuth) adjusts the end height. sweep is the total twist in radians. join=True sews corresponding boundaries to the preceding course if rings agree. Keep all input functions periodic.

The grid is placed from section ellipses first and developed into planar panels with inverse_cut.develop. export(path, pattern, anchors) writes wardrobe NPZ and metric SVG stitch lines without seam allowances. Keep the named waist anchor or override anchor on wear. In Blender wear(path, transforms, support=..., falloff=..., colliders=...) takes a rigid transform per frame. Animate the parent by the same relative track. support is the fraction of each chart pinned to its moving foundation, followed by a graded release. Full support emits one local rest sample. Partial support simulates on the welded fit with native Blender Cloth. Supply an explicit collision collection for interaction. Default is an empty collection. To solve from flat rest distances instead use inverse_cut.drape or sewn_motion.

This workflow assumes sectionable surfaces such as a waist, bodice, segmented skirt, or flared shell. It does not infer sleeve branches or automatically fit concave folds. Validate full seam lengths and strain before physical use.

## Articulated cuts with permanent seams

Use metres and a body in an A pose (+Z up, front toward -Y). Bind and posed skin arrays must have identical vertex ordering. The garment is independent of the skeleton. Supply the same body geometry used to draft the block.

```python
from operators import sleeved_cut, sewn_project, cloth_finish, wardrobe, pattern_cut

# bones maps "neck" to the neck base and "L", "R" to (shoulder, elbow, wrist).
pattern, split = sleeved_cut.block(rest_skin, bones, ease=.027, length=.55)
sockets = sleeved_cut.mounts(pattern, split)
wardrobe.save_cut(path, pattern, sockets)
svg = pattern_cut.layout_svg(pattern)
cache, faces, index = sewn_project.solve(pattern, rest_skin, motion, triangles, sockets, fps=24)
detail, quads, uv, charts = cloth_finish.finish(pattern, cache, index, n=3)
```

The last two calls accept any compatible tailoring.Pattern. SciPy is needed for the sparse solve. Use sewn_motion for loose edges, native Blender sewing and explicit collider collections. Inspect its diagnostics["gap"] before welding. Where a seam must stay closed, sewn_project merges DOFs first. Flat edge lengths and diagonals compete at eased seams. This mode uses a local skin fit, directional clearance, soft mounts, fixed-step inertia, gravity, bending regularization and approximate vertex repulsion. It starts from placed panels. It is not a flat-to-body sewing simulation. Do not weld open plackets, vents or zippers that need to open. Loose capes and skirts need a different follow model.

cloth_finish interpolates charts and welds matching boundary samples. Compression along the two chart axes gates two bands of synthetic detail. Use depth=0 to isolate the dynamics. UVs are per corner in metres. In Blender, pass detail to guided_cloth.capture and assign textile.cotton with UVMap. textile.sweep, collar and patch_mesh build attached finishes. These trims do not push on the solver. Check motion with body collision overlays, including between bent arms and the chest. Vertex projections do not guarantee separation of edges and triangles. Compare collision results on the actual render topology and after adding thickness when applicable.

### Closed sleeves with native Blender Cloth

For fast rotations, check the assembled A pose against the actor before playback. Use sleeved_cut.block(..., set_in=True) to transition from the oblique armhole into the upper sleeve. Use wardrobe.fasten and native_drape.fit_shell, then native_drape.simulate with the moving actor in the collision collection. This branch measures spring lengths on the fitted assembly. No flat sewing springs are active. If the sleeve rides off the elbow, wardrobe.sliding_anchors can add sparse weighted pins. It changes the guide coordinates and weights in place. Explicit mounts are preserved. Bind on rest skin, not on frame one of an already posed take.

Use cloth_finish.fair_cache on the coarse samples to limit chatter and cloth_finish.finish(..., depth=0) for pure interpolation without procedural wrinkles. The filter attenuates secondary folds. garment_motion.contact_cache and resolve_crossings are bounded proximity corrections, not a collision guarantee. Check the evaluated garment with thickness, collar and all trims against the animated body. An all-surface outside shrinkwrap can make tightly folded garment contacts worse. Preserve the pre-modifier result when that happens. textile.topstitch consumes a moving polyline and normals and generates discontinuous thread geometry with fixed material stations.

### Static fine-grid resettling

For a supported pose, keep the coarse Cloth result and evaluate native_drape.resettle with the original pattern, welded positions and index. The input masks are per **refined** panel grid, combined with maximum weight at shared vertices. Use the coarse mesh vertex mass as coarse_mass. The fine pass preserves the coarse total mass budget and caps the self-collision gap relative to the lower tail of the refined edge distribution. This is a numerical convention, not measured cotton properties. Fine sampling changes collision, bending and solver convergence. Inspect the actual posed mesh and compare its edge lengths with the input. Use the identical pose, light and material for comparisons. Check seams against the base garment separately from body contact.
