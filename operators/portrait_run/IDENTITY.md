# 已有角色的正面保护与侧面验证

在原始 portrait 归档之外建立候选。保留原版，按同一相机、表情、光照检查正面、斜面、侧面。不能因为顶点投影一致就认定身份一致。

```
animweaver identity-study head views.png new-study --dense
animweaver compare-mesh head/Portrait.blend new-study/Study.blend Portrait
```

- head 需要 mesh.npz、controls.npz、atlas.npz、Pigment.png、input.json 和原生 Portrait.blend。views.png 必须对应原标定的正、斜、侧等宽横排图，要求侧面背景干净。--head 可替换为同网格的毛发库。头发必须来自同一静止头部。
- --dense 调用已配置的 MoGe-2，用三视角深度与法线一致性辅助求解。未启用时用斜面检测点、正面视线方向和侧面轮廓。依赖 FLAME lab、原检测器、人像分割、Blender 与 Cycles。
- 可选 --body body.blend --mesh "Torso"。传入与头部局部坐标、朝向和单位一致的中性肩颈网格。使用网格自身的局部坐标，要求颈部存在完整横截面，主体第一材质为基础色常量的 Principled。最窄截面切环、桥接与材质过渡只用于中性展示。没有转移面部表情、颈部骨骼或身体动作到焊接后的副本。
- Study.blend 的 Portrait 为原有头部，Depth candidate 有独立 Profile residual 形态键。显示任一版本时同步切换视口与渲染可见性，避免表面重叠。Observed facial fibers 是独立胡须层。Follicle tint 由投影与原贴图的相对亮度差决定。关闭材质中 Observed stubble 节点的混合系数可以单独验收。深色阴影、头发遮挡、侧视角盲区都可能污染胡须估计。此入口针对已有可见胡须的角色。
- Original、Depth、Dressed 分别表示保留原脸、独立深度候选、加入胡须及可选连接的中性预览。Dressed 不表示服装已经制作。保留原归档与候选输出，未经视觉确认勿替换角色库。

## 其他资产的参考检查

`animweaver evidence new-fields view1.png view2.png` 输出相对深度、法线和镜像一致性置信度，Evidence.jpg 从左向右为原图及以上三项。优先给每个视角单独的原始图。单图结果不具备真实尺度，多联图也没有自动校准到同一坐标系。证据不足的部位要从已有专业资产、分层遮罩或更多参考中补充，不能将整图当作几何真值。
