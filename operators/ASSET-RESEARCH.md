# 从人脸管线到一般资产

本轮采用已有求解器和既有 Blender 安装。下文的商用软件仅作工作方式参考，未复制节点、素材或代码。项目许可证不自动覆盖依赖、训练权重或输入资产。

## 1　逆向渲染

实查 experiments/path-fit/solve.py 第 10、30、83–85 行。它累加历史形变，将头部毫米换成米，按面部权重去除部分亮度偏差再放大目标残差。对其它资产照搬会丢失真实的整体色差。复用 [path_fit](surface_edit/path_fit.py) 的 PRB、分阶段解冻和共享 UV 梯度。[Mitsuba](https://github.com/mitsuba-renderer/mitsuba3/blob/master/LICENSE) 和 [Dr.Jit](https://github.com/mitsuba-renderer/drjit/blob/master/LICENSE) 均有附条件再分发条款。本机已有 3.9.1 和 1.5.0，RTX 5060 Ti 上使用 cuda_ad_rgb，LLVM 初始化有告警。未安装 [nvdiffrast](https://github.com/NVlabs/nvdiffrast)，其 [NVIDIA 专用许可](https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt) 需单独核对。光栅化适合快速可见性与轮廓，当前没有理由为相同输入换掉路径积分器。

## 2　材质重建

[Materialize](https://github.com/BoundingBoxSoftware/Materialize) 是 Unity 项目，GPL-3.0，可独立制作候选贴图。未引入其运行时或复制实现。贴图推导不能保证从单张图分离光照。旧 [bake](portrait_run/bake.py) 有头部坐标门限和虹膜逻辑。通用部分保留 UV 覆盖、可见性和多视图权重。用已知照明下的线性 RGB 配准图比较各视角，先只开 material。换光后仍在表面固定的高光需要重新区分反射和底色。

当前 skin_layer 是漫反射与 GGX 粗糙导体混合，含法线贴图。path_fit 中的参数路径与该结构绑定。不能直接映射任意 Principled 节点树，alpha 也不能直接视为 Blender roughness。多材质岛、接缝重复顶点、金属与纤维着色需独立验证。

## 3　几何重建

[COLMAP](https://github.com/colmap/colmap) 提供相机恢复与多视图立体，[新 BSD 许可](https://colmap.github.io/license.html) 另列依赖。当前 PATH 无 colmap。适用于同一刚体、足够重叠且有纹理的实拍输入。生成的多视图可能自相矛盾，先核对共享特征与重投影。已有相机时跳过 SfM。复用 [register_depths、reconstruct_target、transfer_topology](surface_edit/reconstruction.py)，保留观测置信度，按部件隔离相邻薄层。用 [transfer_detail](surface_edit/detail.py) 在局部旋转坐标迁移细节。已用于 [render_cache](surface_finish.py)，无需另写服装细节传输器。低置信的背面保留设计几何。

## 4　影视终渲

[RenderMan LPE 案例](https://renderman.pixar.com/robot-room) 与 [Arnold AOV](https://help.autodesk.com/cloudhelp/ENU/AR-Maya/files/am-Arnold_for_Maya_User_Guide/render-settings/aovs/arnold_for_maya_aovs_am_The_Attribute_Editor_html.html) 提供分离光路和光源的工作方式。两者按各厂商授权使用。现有 [Cycles passes](https://docs.blender.org/manual/en/dev/render/layers/passes.html) 可先输出线性多层 EXR，拆开漫反射颜色、直间接光、光泽、法线、深度和灯组，粗糙度另接 Shader AOV。已有 [render_gate](surface_edit/render_gate.py) 可按分区否决退化，灰度梯度不能替代 RGB 检验。本次留出视角仍在 Mitsuba 内，未验证跨渲染器颜色、法线与粗糙度一致性。

## 5　程序化资产

[Houdini Sweep](https://www.sidefx.com/docs/houdini/nodes/sop/sweep) 把路径和截面分开，[Substance Flood Fill](https://experienceleague.adobe.com/en/docs/substance-3d-designer/using/substance-graphs/nodes-reference-for-substance-graphs/node-library/filters/effects/flood-fill-to-random-color) 按独立区域变化。两者为商业工具。现有 freeform.sweep、textile.sweep、surface_fields.publish 和 finish.finish 可分别承担截面、动态缝边、属性传递和静止空间采样。区域级变化应由部件 ID 稳定驱动，同一块石料内部再产生连续细节。可参考 [Infinigen](https://github.com/princeton-vl/infinigen) 的程序化场景生成，主仓 [BSD-3-Clause](https://github.com/princeton-vl/infinigen/blob/main/LICENSE)，暂不将整套环境生成框架引入插件。

## 可复跑证据

从 media-tools/reference-materials 以 experiments/portrait-kit 的 Python 运行

    python -m tests.check_asset_fit comparison.png
    python -m tests.check_path_fit

首项使用 17×17 曲面、16×16 UV 图、96×96 线性图、两台拟合相机和一台留出相机。9 轮、每像素 12 样本，只修改材质。约 8 秒含进程启动，非生产速度。target_mode="linear" 输入须为对齐的非负浮点 RGB 和二维有效权重，不能直接输入显示编码截图。原有 log_delta 调用保留。测试图列顺序为参考、初始、优化，最后一行留出。整帧线性 RGB 平均绝对误差含背景，留出视角 0.01270 到 0.00140。参考和初值仅底色不同，不能据此宣称其余通道被唯一恢复。

旧 check_inverse_shading、check_reconstruction、check_detail、check_feedback、check_triangle_feedback、check_multiview_surface 运行成功。它们均为独立检查。下一次真实验证优先锁定一个已有 UV 部件，留一机位和一组灯不参与拟合，在 Cycles 复核轮廓、颜色和高光，保留原材质副本。不将模型得分或模拟器内部损失当作终渲证明。
