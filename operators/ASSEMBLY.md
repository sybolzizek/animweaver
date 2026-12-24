# 装配资产与镜头交付

从仓库根执行 `node reference-materials.mjs doctor`，再按需使用 `tools portrait`、`tools groom`、`tools cloth` 和 `tools delivery`。本页列出需要 Python 或 Blender 脚本连接的步骤。操作工作区版本时，先将仓库绝对路径加入 sys.path 首位，再导入 operators 并核对模块的 __file__。全局安装和工作区可能显示同一版本号。

|已有输入|入口|输出与检查|
|---|---|---|
|三栏人像参考|[portrait_run/run.py](portrait_run/PIPELINE.md)|独立头模与绑定，须配置实验室模型。原始截图另存，不替换来源|
|已装配 FLAME 笼、主视角和可选斜面|portrait_run.assembled.refit|毫米、Y 向上、Z 向前的形体和正交相机。其他拓扑需另建对应点|
|相机、可见掩膜、表面法线|portrait_run.reflectance.normalize、reference_fields.atlas_pull、reference_bake|相对色差、分频信号及带深度可见性的 UV 图集。单图无法确定真实 BRDF|
|眼骨、眼睑环、原生眨眼键|portrait_run.lid_contact.blink_samples、lid_rig.setup|接触修正与中间弧线键。附属曲线需另传位移，睫毛旋转另检|
|求值后的头模与眼部材质分区|portrait_run.optical_check、contact_mesh|对照投影下睑与三维相交，检查转视和眨眼全程，见[接触说明](portrait_run/PIPELINE.md)|
|发丝路径、分割和多角度相机|multiview_groom.HairView、bundles|绑定根部、调整发束。遮挡方向降权，长度和分缝调整后复查侧面中段|
|动画环形网格、碰撞体|tube_drape.split_grid、drape、wrinkle_delta、transfer|米制双裁片、原始缓存和局部位移。先看原始漂移，再看密网格。整件服装还要匹配袖山、袖窿与缝合边|
|前镜头末帧、独立透明渲染|shot_bridge.inverse_crop、over|继承像素变换，先预乘再插值。切换资产时另查锚点、尺度和遮挡|

## 镜头接续

相同世界坐标下，若角色整体按 s 倍放大且接触点 A 固定，原相机位置 C 换算为 A + s(C − A)。沿用方向、传感器、焦距和像素裁切。不同相机纵横比先换算传感器适配。下例的 center 是归一化源图中心，offset 是像素偏移。

~~~python
from operators.shot_bridge import inverse_crop, over
h, w = plate.shape[:2]
transform = inverse_crop(w, h, scale, center, offset)
image = over(plate, rgba, transform)
~~~

plate 和 rgba 保持相同尺寸、颜色空间与通道顺序，使用 0 到 255 标度，rgba 为 uint8 直通透明度。输出浮点，编码前再限幅。切换第二只脚、不同裤管或其他遮挡物时，纯平移与短叠化容易重影。优先沿用同一前景模型，必要时拆出遮挡层并单独对齐。检查切口两侧逐帧画面、音轨尾部和时间基，避免重复末帧。

## 本地回归

在源码仓库运行 npm test。配置好的 Python 运行 tests/test_reference_pass.py、tests/test_view_fitting.py、tests/test_shot_bridge.py。Blender 使用 -b --python-exit-code 1 -P 分别执行 tests/check_lid_contact.py、tests/check_sewn_motion.py、tests/posed_costume.py。打包后从解包目录重新检查 tools.json 中的模块和指南，确认实际导入位置。回归不评判身份、表情和材质。

## Inverse drafting and sewing

Use operators.inverse_cut for a registered quad grid per cut, in metres. Supply separate observations for different physical surfaces. Split near darts or sharp turns where a sheet cannot flatten cleanly. The module does not infer cut boundaries from a photograph.

1. Call develop(grid, ease=(row_factor, column_factor)) in the Python environment with SciPy. Feed the result and placed grid to Pattern.panel. Use Pattern.sew with matching edge IDs, including the endpoints of junctions. Check inspect_seams for free edges and unequal rest lengths. The topology check alone cannot detect self-intersections.
2. Call save_cut(path, pattern, charts). Each named chart supplies uv shaped like the grid with two channels, w as a 2D pin field and mat as a material slot. In Blender use pattern, pins, uv, slots = load_cut(path). Set up collision proxies with native_drape.collision_set. Call drape(pattern, pins, colliders, frames=18, limit=.02). This is a static fitting tool. Use sewn_motion.solve for animated guides.
3. Retain raw and bounded positions. Compare strain_report on placement, raw settling and bounded positions. Strains are relative to the flat cut and do not measure physical stress. Check high row turns against intentional folds. A sharp turn before simulation can produce a raised ring even with correct topology. Use blend_transition(grid, start, end, limit=...) before developing the cut on a new sample. Recheck matching side seams, body clearance and the profile. Avoid smoothing intentional turnbacks.
4. Use faces with points[-1] and loop UVs from load_cut. Keep the fabric grain chart from pattern_cut.transfer_uv separate from projected texture coordinates. Check fur roots, trims and pockets against the final subdivided surface. Render front, back and close views before accepting a fit.
## Dressing and contact

Use operators.dressing alongside inverse_cut. Register open cross sections in world space before fitting. register_opening translates the transverse bounding centres and preserves support height. Filter out tongues and laces when measuring an opening. open_rim supplies an uncapped elliptical proxy with a lip and inward normals. It approximates the rim only. Inspect foot contact and the leg axis again after bending.

Distribute excess rest length with edge_ease(flat, partner, extra=..., distribution=..., rows=...). Match notches first. Inspect the deployed transition before solving, especially the tangent at the crown. dress drives assigned pins over a ramp before gravity settling. Free the middle of the panel. For animated fittings, sample body, lining and supports from the same pose per frame. Use moving_form before native_drape.collision_set and sewn_motion.solve for arbitrary trajectories. Keep baked UVs and bindings separate from the physical rest shape.

Check the evaluated surfaces with tailoring.crossing_faces. under_layer is a bounded one-way clearance pass on a lining, requiring a well oriented outer surface and supplied outward directions. It cannot resolve multiple competing constraints. Verify support, inner folds and clipping in front, side and back renders. A pose cache requires fresh contacts for new animation.

For direct 2D drafting use pattern_cut.draft_block(stations, shape, crown=None). Station columns are row index, grain height, left edge, right edge in millimetres. The optional crown takes a starting row and one end-height adjustment per column. Use independently placed guides with the same indices. Use layout_svg(pattern) for metric seam lines without seam allowance. Check pairing against the cutting plan before solving. For coincident paired boundaries use sewn_motion.solve with self_contact=True and exclude_stitches=True. This disables self-contact at paired vertices, so check folded edges separately. Solve inner layers first and feed their welded moving triangles to dressing.moving_form for one-way outer collision. Compare standing, motion onset and hold frames for lost slack and foot support.

## Joint panels and moving contact

Use pattern_cut.articulation for signed length changes with a transverse profile that vanishes at shared side seams. split_courses separates panel rows and returns the old-to-new index mapping. Preserve this mapping for accessories and span_history. Check both arc and chord through motion. Their difference includes body curvature, not only wrinkles. Use dressing.hinged_support on both contact proxies and render cages, with the same world pivot and angle. Check the near and far view before accepting the clip.

Run Blender tests/check_rest_metric.py before relying on flat rest keys. In the tested Blender 5.2.5 environment a free 200 mm panel stayed at 200 mm with a 240 mm rest key. An assigned pointer does not verify rest length transfer. sewn_motion.solve(metric_limit=...) optionally replaces the key with Basis and derives bounded isotropic shrink from the incident flat / placed area ratio. Check local compression and expansion on separate coupons. This approximation cannot preserve different warp and weft lengths or model darts faithfully. Keep it opt-in. For close-up work validate directional lengths under load.

For assemblies containing separate curves, mesh shells and fasteners use dressing.assembly_cage(root, objects, lower, upper, resolution, deform). Bounds and the vectorized coordinate transform are in root space. The editable lattice precedes pose deformation. Check linear scale, mirrored instances, clearance and ground support on the evaluated result. Keep the response zero outside the fit zone. Re-solve any collision surfaces whose contact area changes.

## Flat pattern initialization in Blender

Use sewn_motion.solve(..., flat_start=True) for actual directional paper lengths. Four simulation frames before scene.frame_start initialize all springs in the flat pose, lock the placed garment, and release temporary pins. Supply collision proxies stationary through this pre-roll. Returned frame count is unchanged. Use either this option or metric_limit. The old rest-key-only path is retained for existing caches. Run tests/check_flat_start.py in Blender with --factory-startup for independent width and height coupons. Real seams, pin tension, gravity and contact can change lengths after release.

### 实穿反馈制版

使用 inverse_cut.respace_notches 保留对位点重采样，再用 validate_spacing 检查局部步长。develop(grid, previous=(old_rest_xy, actual_worn_xyz), feedback=...) 需要相同网格对应关系，输入上一版纸样和实际穿着坐标。先排除缝合异常，避免把合并引起的长边当作松量。balance_seam 按区段分配额外长度，top 对应首行，bottom 对应末行，配边方向须一致。

sewn_motion.solve(flat_start=True, diagnostics=report, ...) 可传空字典。pairs 是原始缝点索引，gap 为逐帧焊前距离，shift 为逐帧原始顶点到合并点的位移长度，均使用场景单位。与纸样逐边长度和碰撞检查一起留档。仅看整条弧长会掩盖邻段压缩和局部拉长。

### 面料质量与穿着检查

米制纸样可传 sewn_motion.solve(..., gsm=面料每平方米克数)，与 mass 互斥。按静止纸样面积合计质量，再均摊到焊前顶点，适用近似均匀网格。mass 是每顶点千克数，旧默认值只为兼容。不同密度区域不能靠全局均摊精确表达。更换质量时需重新验证弯曲、拉伸、剪切、缝合力和阻尼。穿着检查应显示人体与内搭，记录临时固定释放后的静置、运动和回落，对照接触、应变和褶皱，不能仅靠外轮廓反推纸样。

### 已装配衣物的镜头预览

沿用现有外形时，先对齐可见人体和内层。native_drape.fit_shell(points, faces, support, gap=...) 接受同空间、法线向外的闭合人体 BVH，沿网格传播顶点净空修正。可传 Pattern.join 的结果。该操作会改变局部尺寸，勿用于纸样反推。凹区、薄层和大三角形应另用 tailoring.crossing_faces 检查最终网格。只在需要动态的区域给 native_drape.simulate 释放权重，其余沿用造型或骨骼动画。静态造型已穿插时不要依赖缝合弹簧拉出人体。

### 多视角穿着资产的短流程

已有穿着网格时，复用面片索引做局部图像配准。reference_fields.bands 分离亮度残差和细节，worn_surface.chart_field(image, observations, size) 按控制点的像素 x、y、可信权重融合多视图，返回纹理与总权重。坐标原点在左上，size 为高、宽。这个入口不做遮挡推断，需要把不可见区域权重设为零。已标定的相机继续用 reference_bake。Blender 侧可直接导入 worn_surface.normals，无需 SciPy。

装配后用 native_drape.fit_shell 检查初始穿着，保留可见内搭。运动优先使用现有骨骼和局部修正形态键。逐帧检查最终网格和跟随的缝线、饰边。光照高频不能直接当成几何，褶皱深度及皮革反射需在侧光下复核。

有顶光的图像可先用 worn_surface.relief_hint(luma, trust) 提供有界的明暗过渡提示，再与其余通道共用 chart_field。它不能区分雨痕、铆钉、投影和凹陷，强反射、已有缝线与独立饰件应降低可信度。不要直接将结果当作深度。

同拓扑穿着动画可用 worn_surface.panel_strain(rest, posed, axis=0, radius=4) 检查局部弧长相对变化。输入为行、列、XYZ，轴沿材料方向。先从无修正确认的骨骼姿态计算，压缩处增强已有折痕，张开处减弱，最后复核修正后的网格。该值是几何应变代理，不能量出面料受力。若内侧顶点被躯干权重截住，先按片区和关节轴分配绑定，避免用世界坐标横向阈值分离相邻肢体。

### 跨工程更换角色服饰

先把衣领、腰线、手腕等锚点变换到同一装配根的局部空间，检查父级缩放。导入时保留衣物内部父子关系与修改器依赖，只让无父级部件挂入适配节点，排除人台、测试灯和相机。核对源动作末帧在目标时间轴上的外推。跨镜道具轮廓有差异时按运动方向移动过渡边界，避免全幅叠化产生两个轮廓。用 shot_bridge.inverse_crop 和 over 在预乘空间合成，再对编码后的交接、闪光、视线与收黑逐段抽帧。

### 复用刚性装配

保留镜头中的原旋转中心和父级比例，使用 rigid_snapshot.snapshot(root, objects, collection) 将已求值的网格与曲线烘到挂点局部空间。仅用于姿态已确定的刚性零件。保留原对象的材质引用，避免把求值依赖图中的临时材质写进工程。保存后重新载入，核对材质槽、数量、局部边界和左右朝向。替换前景时也要检查倒影、邻接镜头与合成脚本读取的旧帧。

### 长发与眼部试镜

用 portrait_relief.comb_rails 插值多条根至梢方向一致的三维导线。各条导线控制点需要按相同部位对齐，位置参数为 0 至 1，抬升距离与导线同单位。返回纤维和承托面。分缝、耳后和后脑交界需逐一检查反向及侧面，硬边承托面在掠射光下容易露缝。

闭眼帧发白时先从实际摄影机向求值场景发射射线，检查命中物体及材质槽，分别排查角膜、眼球与眼睑贴图。眼部像素可能在静态拟合时被错误投影到皮肤。lid_contact 与 lid_rig 只解决几何，仍需清理贴图。合成前检查 Blender PNG 的位深，16 位输出接入 shot_bridge.over 前应按 257 换算到 8 位。

### 穿着状态下的长发与裁边

先按部位和方向挑选承托面，再将各帧求值网格转成世界空间 BVH。前发与后发分别调用 guide_motion.directional_clearance(points, tree, axis=1, outside=±1, gap=..., reach=...)。符号指向离开身体的方向。射线从外侧取首个命中，横过胸前的拳头或道具会把整束头发拉到最外层。将掠过的肢体与持续支撑的肩、领口分开建树，掠过物另验局部接触。根部按颈部矩阵运动，长度方向渐入延迟，在投影后向相邻导线平滑分配偏移。将结果转回局部空间，用 guide_motion.sampled_offsets(obj, frames, offsets) 写入原生 CURVES，每个样本为相对静止点的 N×3 位移，承托发片同步。存储量为 12×点数×样本数 字节，优先选转折帧。投影复查只覆盖采样点和所选轴，不保证子发丝、帧间或双向碰撞，需看固定侧后机位与正面运动。

从绑定网格取面生成短裤、袜口、袖口时向两边多取一圈以上，保留下方连续皮肤。在细分和实体化前对独立衣片调用 panel_cut.trim_panel(obj, axis=2, lower=..., upper=...)，边界用静止局部坐标，插值保留顶点组。不要沿面心阈值直接截断可见边缘。用 Blender 后台运行 tests/check_worn_guides.py 可复核双向间距及裁边权重。

### 多层长发与穿着形变

1. 先把绑定的人体、衣片、扣件和用于碰撞的肩部副本放入同一套 worn_cage.shared_lattice(objects, bounds, modes)。bounds 是世界坐标上下界，modes 的每个函数把 N×3 世界坐标变为 N×3 位移。给返回的形态键设置权重，在骨架之后求值。头骨、眼球和头发不要重复套笼，颈根过渡渐退，固定机位查颈部接缝。没有进入同一变形链的代理网格会导致接触漂移。
2. 每帧由真实骨骼矩阵生成世界空间导线目标。guide_motion.layered_follow(targets, release, softness, fps=24, tied=None) 接收 帧×导线×点×3，后三种权重广播到 导线×点，范围 0 到 1。release 从发根的 0 过渡到自由段的 1。softness 在贴身层用小值、外层用大值，重用 soft_motion.lag 的阻尼响应。tied 指定同一束带内的点，在 release 和 tied 都为 1 处保留初始相对位置，共享质心位移。分属不同对象的发束需合并送入或独立对齐锚点。不要把外层与内层投到同一深度。
3. 惯性应在完整等间隔序列上计算，再按转折和接触时刻抽样。空间投射随后执行，导线与底片使用同一份偏移。保留固定后机位复核层次与发绳收束，以及正面近景检查眨眼前后的眼睑纹理和角膜。该流程不守恒长度，不处理发丝自碰撞。后台回归 tests/check_layered_follow.py。

子发丝检查。保存工程后在两个导线样本之间取帧，从求值对象的 position 属性取世界坐标（乘 matrix_world），按曲线分层抽样。分别检查向外投射的位移与实际渲染，报告轴向修正量，不能把它当成有符号法向距离。若导线无穿插但内层发丝越界，在建束时用 guide_motion.bundle_reserve(guides, strands, positions, axis=..., outside=...) 估计每条导线每个采样点向内的厚度。参数 positions 与 comb_rails 的横向参数一致。用基础间距投射，命中区额外沿外向留出厚度再平滑，避免对悬空段整体加厚。默认 99% 分位允许离群发丝，量化全部子发时用 quantile=1。弯曲表面或侧向散开的发丝仍需单独复查。

### 已有发丝的二次分束

使用 multiview_groom.bundles 的路径标签或按完整路径重分组，再将实际穿着姿态的发丝传给 rain_groom.shape_locks(paths, labels, spread=..., stagger=..., anchor=...)。spread 与输入坐标同单位，anchor 为发绳等固定区的逐点权重。输出按束横向展开并错开长度的发丝，以及对应原路径的浮点采样索引。静帧验收后，动态重建要使用相同标签和种子，对每帧求值路径做一致变换，随后重新检查接触。不能把修改过点序和长度的静帧直接叠加原动画偏移。注意短发的发梢距离上限会把长发拉回头皮，分开处理头皮根部与肩背区。并排检查无降噪和降噪片，避免低采样将发丝抹成色块。

### 从母版重建长发

先查最终工程中的曲线对象名、材质与原始坐标，沿输入资产追溯到生成发根和主体发流的工程。多视图校正和湿发聚束只修正已有轨迹。若目标发型与旧导线走向不同，优先从可迁移的原生发丝和真实头皮建立新分区。用 portrait_run.portrait_groom.installed_surface 在中性头模建立采样器，SurfaceSampler.rebind 对齐根部。先定偏分，再用 rain_groom.comb_sections 和 settle_locks 单独处理贴头短发。分缝有灰斑时，part_fan.grow_part(surface, line, direction, lift=..., length=..., density=..., thickness=...) 在实际头皮分缝两边分别生长，line 和 direction 是逐站 N×3 数组，density 为每段根数。检查顶视和斜视，避免高光连成整条。

长发续接可用 strand_extension.continue_paths(paths, stations, steps=...)。输入皆为发丝数×点数×3，局部单位一致，保留原始各点，以末段切线接入逐发过肩、束发与尾梢站点。另行重算半径，检查过肩间距与发绳接触。只生成静态路径，不保证碰撞与等弧长。以统一灯位和头部坐标比较，另留背光检查。眼部遮挡、颈部衔接、后发明暗层次分别验收。

### 同一身高下校正穿着比例

用正交机位、相同地平线和头脚尺度对照参考与上一版。把靴口、膝线、裙摆、裤腰、下摆和肩颈的源高度、目标高度、宽深倍率按升序写入 section_map.section_values。自变量以外的列独立做分段单调 Hermite 插值，端点之外返回常数，故高度映射需覆盖全身。对实际穿着表面和每个附件使用相同坐标系。先读取求值后的变形组，再烘焙网格。肘、手、手指和腰部会占用相近空间，不能用横坐标阈值选择同一身体上的不同骨段。用 section_map.region_weights 从前缀集合读取求值权重，手臂与护具共用其局部变形；对比侧面及手部近照。垂带按变形后的实际衣面再投射。

旧发束延长后若出现整齐的横向波纹切换，用 section_map.relax_paths 按各束长度渐变平滑，保留起终点；它不维持弧长，之后必须复查贴肩区和发绳。由发丝与束带高度平面的交点重算发绳中心和半径。静态几何烘焙不会自动保留动作，接入镜头前需转移绑定。最小检查 tests/check_section_map.py。

## 穿着网格转动作代理

袖口、衣摆在空间中贴近时，用 garment_regions.surface_regions 在腋下等截断掩码内按拓扑选种子，避免最近点跨层串权。返回的图仍覆盖全网格。用 diffuse_region 固定明确区域，只让过渡带扩散，禁止传播的边界也要固定。重排顶点后重建缓存。减面前检查双层壳，腿袋与手套等独立附件按归属绑定。逐点验证骨权重和为 1，再看抬臂、交叉、下潜和背视渲染。回归见 tests/check_garment_regions.py。

## 将高精度外观接回运动骨架

render_layer_bind.evaluated_layer 在选定帧复制求值后的表面、UV 和材质，原生发丝单独保留。求值快照会固定表情和修改器效果。若需要眨眼或运镜中改变视线，请保留原头部控制器、形态键与眼睑随动，替换静态头面层，检查重复对象。

更新依赖图后，向 Carrier 传入运动网格、目标骨架及与网格同序的骨架静止空间坐标。按服装层和部位分别 patch，再 bind，设置距离上限防止串层。只在需要继承载体形状修正时使用 adjust。刚性附件用 mount_rest。先用同灯同机位比较源资产、运动网格和装配结果，再检查负重姿态与转头。带平移物体及刚性骨挂接的回归见 tests/check_render_layer_bind.py。

### 近景外观验收

同机位比对装配前后只能发现装配损失。另取原始参考，检查眼睑、眉弓、脸颈交界、发束负空间、内外领相交和翻领宽度。保持姿态，分别输出原帧、高采样、换主光、单项资产变化的原尺寸局部，避免同时改变镜头和材质后归错原因。头发检查世界空间直径（局部半径乘 2 及物体缩放，非均匀缩放应按切向横截面测算），再看发束共向高光和发梢分离。不要将单个造型的半径上限作为默认值。

### 多人接镜

用 rigify_targets.bake_targets 接收骨盆中心、躯干和头部静止姿态的旋转增量，以及四肢末端、屈肘屈膝目标和末端朝向。输入使用同一骨架空间，按时间顺序传入独立的 previous 字典。需先在目标 Rigify 上启用 FK。对比骨端偏差后，另查求值表面的接触、穿插、接地和连续轮廓。

对使用 Geometry Position 的材质，检查角色平移、下蹲时分区是否随世界高度漂移。render_layer_bind.bind_rest_position 可在独立渲染网格上将指定遮罩输入接到静止坐标属性。原来在世界空间绘制的遮罩需传入原作者姿态的矩阵。环境湿度等真正依赖世界位置的输入继续保留。回归见 tests/check_render_layer_bind.py。
