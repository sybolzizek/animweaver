# 三视图重建的执行路径

入口为此目录的 run.py。此前 component-fit 和 face-fusion 独立读取其他样片的 NPZ、眼部手标点、相机和区域，快速入口只在 solve.refine 使用了 surface_edit.quality。当前入口从本次输入重新生成观测，不调用旧样片脚本。

|阶段|实际调用和输出|边界|
|---|---|---|
|检测和初解|multiview.raw_detect、Profile、fit.solve、fit.pose。共享身份参数、正面表情与下颌及侧影初值写成 mesh.npz 的 initial|初解仍用 FLAME 拓扑。无额外训练|
|相机和脸部网格|solve.refine 估计正面与斜面正交相机。ProfileRays 持续更新侧面水平和斜向外轮廓。移除眼周专门的正则加权。保存 stages.npz 的 sparse|皮肤求解只含皮肤三角形。眼球在后续组件求解中运动|
|分层观测|surface_pass.sample_views 调用 observe、observe_vertices、moge_geometry 及本机 SegFormer。用语义置信度、镜像法线一致性和可见性排除不可靠观测|分割用于筛选观测。二维标签没有直接当作三维真值。估计的相对深度需要各视角校准|
|稠密曲面|estimate_relief 合并跨视角一致的法线与深度。build_section_network 建立二维自适应截面，section_evidence 取局部变化，surface_rows 构造三角面法线导数。fit_evidence 同时接收这些项、view_system 的关键点和侧影。三档 GraphLevel 使用局部刚性约束，local_guard 复核累积形变，保存 detailed|三维尺度使用模型名义毫米。每项 before/after 为此阶段线性残差范数，不能跨项相加，也不评价后续眼部结果|
|形体与终渲反馈|render_constraints.preserve 在稠密求解后建立当前参考图的相对距离约束。提供 --feedback-from 后，加入同一素材上一版正面和斜面终渲的差异。按置信度调整位移场正则，使用 constrained_step 和 local_guard 约束网格，更新眼睑目标，保存 detailed|用外眼角间距和方向消掉平移、尺度和滚转。遮挡或表情会干扰检测，需核对渲染图|
|眼球、眼睑和接触|eye_pass.assembly_fit 用 OpticalAssembly 和 fit_components 先联合求每侧眼睑和眼球，再用 binocular.bundle 求双眼球心、尺度、旋转与各视图共享注视目标。检查正面中心误差和眼睑接触。compose_patches 合并，inspect_surface 检查最终网格|第二步固定眼睑，使用检测到的虹膜包围椭圆和上下眼睑估计可见弧。拟合时允许视图之间注视不同，导出统一使用正面解。负间隙表示离散采样低于期望值。--baseline 跳过形体反馈及双眼联合步骤|
|装配和导出|mesh.npz 的 vertices 同时交给 oral、controls、bake.project、groom.build 和 Blender。fittings 使用变换前的眼球材质坐标，ocular 使用随动角膜和固定拓扑睑缘，native_rig 使用更新后的眼球中心和眨眼键，check_rest 逐点验证|两次试渲反馈仅校准贴图。独立目标网格再拓扑、完整物理逆渲染和贴图光流没有在这条同拓扑几何路径中运行|
|复核|geometry_audit.py 从 mesh.npz 读取控制笼，使用相同细分、灰材质和灯光。用 --previous 复用同张图上一次的投影矩阵|这是几何变化对比。参考图没有扫描真值|

## 跨素材对照

默认在初拟合后解析各视图一次。semantic_support.fuse 只在可见、靠近原检测点的列上融合眼睑、上下唇及鼻底。正面和斜面的置信度用于相机重估、稀疏与稠密关键点、虹膜及睑缘接触求解。初拟合本身不变。侧影与 atlas 的侧面投影共用鼻尖附近的水平原点。沿射线向内检查皮肤或颈部支持，排除低支持区间后才构造 profile_rows 的峰谷和曲率项。solve.refine 在位移场上加入邻边差分项。缺少分割模型会跳过语义融合，正式对照请加 --require-dense。

每份参考图用相同参数各跑一次旧版和新版，所有输出目录需为新目录。下例沿用下文的 Python 和算子目录变量。

```powershell
& $py "$op/run.py" $sheet $old --baseline --geometry-only --require-dense
& $py "$op/geometry_audit.py" $old "$old/audit"
& $py "$op/run.py" $sheet $new --geometry-only --require-dense
& $py "$op/geometry_audit.py" $new "$new/audit" --previous "$old/audit"
& $py "$op/transfer_audit.py" "$new/audit"
```

transfer_audit.py 可一次传入多个新版 audit 目录。检查初拟合一致性后，在旧版相机下对比各版控制网格，输出顺序为旧、新。side 是侧面可见皮肤共同扫描行的水平轮廓平均绝对偏差。eye_iou 是剔除非脸部遮挡后深度测试可见的眼球与参考眼区分割的交并比。corner_x_mae_px 比较两侧嘴角投影与唇区水平端点。local_peak_mm 为相对于初拟合的位移减去一环邻点平均位移后的最大模长。所有像素量都按各视图检测分辨率报告。控制网格与细分渲染边缘会有差异。上述观测与拟合共享输入和分割器，需逐视角检查退步，不能作为独立身份相似度或三维真值。

## 从灰模继续制作头肩像

finish_fit.py 只读已经完成的三视图求解。需要 mesh.npz、stages.npz、timing.json、solve-trace.json 及未移动的原始三视图。通过眼部控制量复算角膜和材质坐标并逐点比对眼球，不重新求解身份。通过原生发束库接入编辑过的造型。每个成品使用独立新目录。以下变量分别指向原求解目录、新成品目录、受信的发束工程及服装选择。

```powershell
& $py "$op/finish_fit.py" $src $dest $groom --wardrobe $wardrobe
& $env:ANIMWEAVER_BLENDER -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$op/export_blender.py" -- $dest
& $env:ANIMWEAVER_BLENDER -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$op/check_finish.py" -- $dest
```

本地样例用 artwork/BladePortrait/Portrait.blend 搭配 scarf，experiments/flame-lab/restored-long/Portrait.blend 搭配 silk。源发束要求与头模共用 Blender 坐标与量纲，按名称前缀读取等采样点数的原生曲线组。发根投射只处理静态附着，长发末端与衣物的碰撞、发际线密度、发缝、颈部截面是否被衣领遮住仍需逐视角检查。当前侧面使用标准正侧相机，成品取景按肩部重新居中。对照图用于美术检查，像素误差测量仍使用锁定相机灰模。

## 单独替换发型和检查终渲

同一参考已经有完整头肩像时，用以下命令闭合一轮反馈。首次制作没有上一版即可省略 --feedback-from。--swept 只在需要向后梳的长发时传入。

```powershell
& $py "$op/run.py" $sheet $src --geometry-only --require-dense --feedback-from $previous
& $py "$op/finish_fit.py" $src $dest $groom --wardrobe $wardrobe --stage-feedback
& $env:ANIMWEAVER_BLENDER -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$op/export_blender.py" -- $dest
& $env:ANIMWEAVER_BLENDER -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$op/check_finish.py" -- $dest
& $env:ANIMWEAVER_BLENDER -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$op/crown_audit.py" -- $previous $dest
```

stage-feedback.json 按 reference、Clay、Skin、Front 分列正面检测比例。两张中间图保留眼球和衣物，隐藏原生毛发，Clay 仅替换皮肤。中间诊断图采样和分辨率低于成片，差异含检测噪声。已有两张 Cycles 试渲用于贴图反馈，形体反馈取上一版 Front 和 Oblique 的实际画面。后两张成品下次可作为新观测，不原地循环改样片。

solve-trace.json 中 preservation 记录目标距离增量与形变范围，eyes.binocular 记录双眼联合步的前后中心投影误差、接受比例、最小间隙和旋转量。每侧 shell 和 attempts 仍记录单侧初始化，before_after_px 记录最终导出姿态。crown_audit 使用同一正面相机测细分头皮最高点与各根毛发最高点分位数，数值为模型名义毫米，不能反推参考人物颅骨。

用 Blender 后台运行 `groom_pass.py -- 原头肩像目录 新目录`（脚本前加 `-P`）。输入须包含原工程、绑定和相机数据。该示例中的发型由 swept_hair.py 定义，通用发束插值用 strand_sheet.ribbon，导线应按横向顺序排列，各导线从发根到发梢的控制点要一一对应。渲染时检查耳前发根与发际线之间是否断开。

用 portrait-kit 环境执行 `portrait_readout.py 新目录 --asset 原头肩像目录`。原始头肩像可以省去 --asset。front 每项为参考和终渲的正面检测值，外眼角间距记为 100。遮挡和材质都会影响检测。optics 比较固定眼球中心和允许补偿平移时，双眼光轴改成平行对中心标记的影响，后者理论上为零。这个对照只说明中心点约束存在歧义，不能据此判定视线错误或直接强制双眼平行。

## 多尺度形体和终渲分层

在上面的三视图命令中给 finish_fit.py 加上 --precision，并设置 ANIMWEAVER_BLENDER。首次制作无需 --feedback-from。若已有同一张参考的旧成品，可以将旧目录交给 run.py 的 --feedback-from。每次使用新的求解和成品目录。精细模式开启分层检查，输出正面与斜面同分辨率的灰模、皮肤和带毛发图。侧面只输出成品。

- render_constraints 在外眼角坐标系比较灰模、皮肤和终渲的有符号跨度残差。只有各层一致的部分保留完整权重。solve-trace.json 的 preservation.views[].attribution 保存皮肤和毛发增量。旧成品如果只有正面分层，斜面使用降权的成品观测。这些差值仍含检测和采样误差。
- refine_domain 在细分皮肤副本上加密，relief_pass 复用可见性、多视角深度、法线和频段分解，积分局部斜率并限制位移。细长或可能翻面的三角形会冻结。通过 UV 上的 16 位 Relief.png 将法向位移传回细分后的角色，保留控制网格、眼球和表情键。check_finish 在重开工程后开关修改器检查实际位移。该检查不保证全局无自交。
- volume_fit 融合三个相机下的外轮廓和发流切线。groom_field 沿已有发束调整走向和外轮廓，固定根部。眉须只使用正面方向。超出观测范围的区域保留原引导。发际线根部、发束数量和大体造型仍依赖输入发型。
- precision_look 将参考皮肤高频强度映射至程序化微结构、粗糙度与色斑，虹膜采用测色和径向纤维。毛孔分布未逐个配准。眼球反光、鼻翼暗线和胡须密度须对照真实画面判断。

运行 `& $py "$op/detail_readout.py" $previous $dest` 得到 Detail.html 与 detail-bands.json。前者只以外眼角对齐参考、上版和本轮的正面图。后者记录各区域相同尺度下的细纹与中频对比度，光照、发丝和遮挡均会改变读数。不要把这些值换算为身份相似度。用 portrait_compare.py 可检查同角度的分层变化。

## 本地依赖和检查

现有环境通过 onnxruntime CPU 运行 MoGe-2 normal 与脸部分割模型。可用 AW_MOGE 和 AW_PARSING 覆盖 surface_pass.model_paths 中的默认路径。分割模型需与本机 SegFormer 类别编号一致。没有下载、训练或分发模型。

在工作区根目录运行，两个输出路径均需尚未占用。

```powershell
$py = '.\experiments\portrait-kit\.venv\Scripts\python.exe'
$op = '.\media-tools\reference-materials\operators\portrait_run'
& $py "$op\run.py" .\reference.png .\new-head --require-dense
& $py "$op\geometry_audit.py" .\new-head .\new-head\audit --previous .\old-audit
```

solve-trace.json 记录观测覆盖、分级步长、证据行数、眼部接受比例与网格质量。eyes 的 1 指模板 X 正侧，-1 指负侧。每侧 before_after_px 依次是正面光学标记、上睑、下睑和斜面同三组，单位是对应观测图像的像素。每组比较眼部求解前后，非新旧成品对比。阶段中的 changed 只统计移动超过 0.000001 mm 的控制点。

## 已装配资产的参考观测

使用 portrait_run.assembled.refit 时提供与 FLAME 对应的当前控制笼、正面及可选斜面，关键点与图像同分辨率。相机按正交模型返回。眼周保护只约束形体变更，不能保证视线改变后仍然接触。将终渲的同视角检测点传入 render_constraints.preserve 的 previous，只传匹配的视角，保存候选增量给下一份工程。皮肤和眼球用同一求值状态的细分网格、相同空间和材质索引，调用 optical_check.ownership，再用下睑曲线运行 below_margin。按同一像素尺度检查超出量和可见区。排除泪线本身、曲线投影折返和细分误差后再定位穿插。

reference_fields.atlas_pull 接收毫米空间正交相机、三角面逐角 UV，末通道为支持权重。混合时必须乘回权重。bands 的照明残差不能直接当位移或实测粗糙度。guide_field 只调整投影切线，受遮挡的深度需要侧面或头皮约束。tube_drape.drape 输入米制动画环网格，列数为偶数，闭合处不重复。先核对原始缓存、碰撞和接缝，再按需用 wrinkle_delta 和 transfer 传递局部褶皱。偏移被限制不等于碰撞已解决。

## 多角度输入与眨眼回归

带有现成装配相机时，surface_pass.detail 可同时接收三组投影、图像和语义，关键点只传可信前两组。reflectance.normalize 用注册法线拟合低阶光照并返回相对色差、细节、局部反差和支持。通过 reference_fields.atlas_pull 深度测试后按支持归一化合并。眼白、阴影、头发误分割和高光影响估计，需中性光复查。

lid_contact.blink_samples 在眼骨枢轴的旋转包络外采样眼睑弧线。lid_rig.setup 用现有眨眼键插值，并将中间样本偏离直线的部分做成驱动修正键。绑定前确认对象空间、枢轴以及左右眼顶点归属。follow_weights 对睫毛只同步根部平移，闭眼时还要核对切线方向。optical_check 与 contact_mesh 必须分开检查。前者评估指定视角下的可见范围，后者检测求值后网格的相交。眼眶内部相交、睑边接触和露到外面的穿插要分别判断。cover_depth 按三角形中心近似，不能当穿透深度。球体包络无法保证角膜和内层睑板之间无穿插。

multiview_groom.HairView 和 bundles 以毫米为单位处理整组曲线。按遮挡和可见侧分配各视图权重。分割缺失不能当成头发不存在。发根需要单独检查，发尖限距不保证发中形状，长度变化后重新测量。回归见 tests/test_view_fitting.py 和 Blender 下的 tests/check_lid_contact.py。
