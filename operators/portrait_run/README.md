# 三视图头模拟合与 Blender 绑定

在 ai-duology 根目录运行。传入横排等宽三视图和未占用的输出目录。图中按顺序放同一人物的正面、约 35–45 度斜面和鼻尖朝左的侧面。适合干净背景、头顶完整、平视、自然闭嘴、短深发。默认使用 ANIMWEAVER_BLENDER 指定的 Blender，也可以传 --blender。

```powershell
& .\experiments\portrait-kit\.venv\Scripts\python.exe .\media-tools\reference-materials\operators\portrait_run\run.py .\reference.png .\new-portrait --budget 300
```

- 实验入口，npm 仅附带算子源码，外部依赖需另行配置。需要 experiments/flame-lab 的模型、标定和 Python 模块，以及同级 portrait-kit 的检测器、虚拟环境和依赖。--lab 可指向等价目录。另需 xatlas 0.0.11，当前安装于 experiments/.freeform-deps。Blender 5.2.5、OptiX 实测。迁移时需另行准备上述资产。
- 计时从 CLI 解析后开始，包括导入数值库、读取图片、几何拟合、UV 展开、毛发、两次低采样渲染、一次材质反馈、工程打包、四张终渲及 PNG 校验。预处理阶段按检查点检查预算，Blender 阶段使用剩余超时。耗时见 timing.json，seconds 为累计时间，worker.seconds 从 Blender 脚本启动另计。超时或失败保留诊断，禁止覆盖旧样片。
- [求解与导出路径](PIPELINE.md) 记录各阶段使用的观测、依赖、验收和局限。带 `--require-dense` 时要求深度、法线和截面证据齐备，且稠密阶段必须改变网格。默认优先执行稠密阶段，缺少模型文件或共同可见点过少时将原因写入 timing.json 与 solve-trace.json。侧面提取失败时会记录降级。xatlas 从头生成 UV。颜色来自可见面投影，用两张实际渲染的反馈校准同一张贴图，烘焙仍可能残留阴影。短发由发流和发际线引导现有束群。虹膜在正面内环估色，低支持时用已有色素。无胡须重建或任意发型恢复。
- 侧面观测可用时，最终网格求解也会使用侧影。横向和斜向采样共同覆盖颏下和颈前转折，每轮更新外轮廓，同时限制越界的内层顶点。静态拟合仍假设中性颈姿，拍摄时的仰俯会影响重建角度。
- 结果为 Portrait.blend、Front.png、Oblique.png、Profile.png、Unseen.png 和计时记录。Profile 用固定侧视相机，Unseen 从反方向观察，没有对应输入。
- 保留 FLAME 2023 Open 及 Callable 授权和署名。模型出处和变更见实验目录 README.md、attribution.md 和 Callable-LICENSE.txt。本入口使用已拟合网格重新展开 UV，不依赖 uv-source.obj。

## 动作控制和回归

在 Blender 选择 Portrait rig，进入姿态模式。Neck 控制转头、侧倾和点头，Jaw 局部 X 轴控制张嘴，Eye.L 和 Eye.R 分别控制眼球。头发随头部刚性运动，舌头和下牙随下颌运动。Portrait 网格提供 Blink_L、Blink_R、Smile、UpperLip 及 Expression_000 至 Expression_099。后者是 FLAME 的线性表情基，单个系数没有固定的表情语义。中性姿态的所有权重应为零。

保留同目录下的 mesh.npz。以下命令需要 PATH 中有 ffmpeg，输出目录需尚未创建。

```powershell
& $env:ANIMWEAVER_BLENDER -b --factory-startup --disable-autoexec .\new-portrait\Portrait.blend --python-exit-code 1 -P .\media-tools\reference-materials\operators\portrait_run\motion_check.py -- .\new-portrait\motion
```

脚本核对静止网格，逐帧检查附属物变换和眼睑驱动，输出 Performance.blend、Motion.mp4 与 attachments.json。动作检查单独计时。检查不覆盖穿模、肌肉运动、发丝动力学或身份相似度。

## 同视角灰模检查

使用 `--previous <旧灰模检查目录>` 会锁定旧相机，将中间网格换成上版成品。此时所有统计的第二组都是上版到新版，额外生成 Eyes.png。不要把该组数值解释为单个算子的贡献。

运行 `geometry_audit.py <已有重建目录> <全新输出目录>`。使用上述 Python 和 Blender 环境，另需 Matplotlib 和中文字体。保留 timing.json 中指向的原始三视图。旧数据缺少侧面相机时，先复算初拟合并核对其与存档顶点的最大坐标差不超过 0.001 mm。侧影缺失或拓扑不符时停止。每个视角对三个网格应用同一正交投影和二级细分，参考图的相机为拟合估计。

- Compare.html 内嵌参考原图及灰模，支持切换和拖动。Comparison.png 是四列对照。
- Displacement.png 用统一非线性色标显示对应顶点位移在最终细分表面的插值。Sections.png 使用原始三角面截线，包含口腔和眼眶内侧。
- measurements.json 和 local-shape.json 依次记录底模到初拟合、初拟合到最终、底模到最终。所有长度按模型名义毫米计。后者用局部刚性配准去除平移、旋转，保留缩放。区域在原始底模上近似选定，鼻尖取最前点周围半径 10 mm。数据反映网格改动幅度，不能当作对参考的还原误差。
