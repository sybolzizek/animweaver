[![AnimWeaver · 杰米完整连招，左半幅白模，右半幅终渲](wipe/jamie.webp)](wipe/jamie.mp4)

[白模与终渲同步对比](../README.md#character-studies)　/　[白模单独播放](README.md)　/　[镜头说明与素材署名](NOTES.md)　/　[安装与使用](../README.md#quick-start)

# AnimWeaver 的 3D 动画制作方式

> 下一步，我想让这个插件辅助 Agent 做出精细的 3D 建模。
>
> AnimWeaver 首发片，01:59

现在我们能展示的是**由人导演、由 Agent 驱动完整制作流程的高质量 3D 动画**。人选角色、给参考、定表演、看成片。Agent 把这些要求落实到可以运行的工程里，从角色形体、服装和毛发，到两个人的动作配合、机位、特效和最终渲染。

## 一拳落下时，哪些东西要同时发生？

[杰米的同帧分屏视频](wipe/jamie.mp4)共 474 帧，左半幅是白模，右半幅是终渲。另有[双画面并排版](compare/jamie.mp4)。打开本地仓库根目录的 `index.html`，选中杰米，点击 **Play split** 就能拖动分界线。在最后一次转身时暂停，用左右箭头按钮逐帧检查拳头、肩部和特效的相对位置。**Compare** 并排显示两幅完整画面，**Clay** 和 **Final** 分别显示单独的白模和终渲。

1. **先看身体。** 支撑脚踩住地面，躯干转开，胸廓展开，拳头落到对手背上。换一个身高或站位，腕部要去的位置、肩的行程、镜头里两个人的遮挡都会变。Agent 可以组合[足底支撑](../operators/footwork.py)、[双人动作求解](../operators/partner_motion.py)和[接触检查](../src/three-shot-inspector.mts)。
2. **再看时间。** 哪一帧碰到，哪里停顿，对手何时被带出去，都影响打击感。用[动作时序](../operators/combat_clock.py)确定接触时刻，再分别处理[表面受压](../operators/contact_corrective.py)和[身体惯性](../operators/strike_response.py)。
3. **最后看画面。** 转身后仍要读得清两个人的方向，爆闪也要从接触位置发出。可以让[摄像机](../operators/impact_lens.py)跟随身体标记，再用投影后的接触点定位[冲击效果](../operators/impact_finish.py)。

这一拳的表演来自导演给出的原片和具体判断。工具提供的是处理支撑、接触、时间和画面的方法。下一场戏即使换成扶住一个快倒下的人，Agent 仍然可以使用其中的支撑和接触计算，重新决定手落在哪、谁先移动、镜头让观众看见什么。

## 资产、编辑器和 Agent 各自做什么

[Tripo](https://www.tripo3d.ai/product-doc/studio/module-post-processing/rigging-animation) 可以提供模型、骨骼和动作。拿到带骨骼的 GLB，就能让 Agent 从已有成果开始。缺少合适的资产时，也可以从多视图参考、基础网格和程序化几何开始，按镜头需要做出脸、衣服和道具。

Blender 和 Unreal Engine 提供各自的制作环境，MCP 让 Agent 调用编辑器已有的能力。AnimWeaver 提供可组合的制作方法，让 Agent 用代码描述角色、服装、动作和镜头之间的具体关系。当前仓库直接使用 [Blender](../docs/BLENDER-INTEGRATION.md) 和 [Three.js](../docs/KERNEL-GUIDE.md)。若采用 UE，由项目自行导入兼容资产和烘焙结果。

**有价值的是同一个方法能服务不同的创作决定。** 例如[里昂的夹克](NOTES.md#leather-close-ups)，试装时肩线偏窄，下一版每侧放宽了 10 毫米，胸围和腰身保持原样。Agent 可以在制版空间重算肩线、袖山和关联裁片，让缝线和五金件一起移动，再用相同动作检查弯臂时的效果。下一件衣服可以换版型、换材质，也可以换一个人穿。

随着模型和工具进步，Agent 可以在更好的资产上工作，也可以用同一批方法完成更复杂的表演。衡量这套方式的意义，最直接的是给出一个具体的导演要求，检查它能否在连续镜头里成立。

## 五组独立作品

| 作品 | 时长 | 观察重点 | 视频 |
| --- | ---: | --- | --- |
| 杰米 | 15.80 秒 | 扫腿、近身连段、大招与收招的完整节奏 | [同步对比](compare/jamie.mp4) · [白模](clay/jamie.mp4) · [终渲](final/jamie.mp4) |
| 魔渊 | 6.50 秒 | 甄子丹面部的眉弓、鼻翼和颧骨在转面时的变化 | [同步对比](compare/mo-yuan.mp4) · [白模](clay/mo-yuan.mp4) · [终渲](final/mo-yuan.mp4) |
| 蒂法 | 6.25 秒 | 眨眼、嘴角松弛、视线重新聚焦 | [同步对比](compare/tifa.mp4) · [白模](clay/tifa.mp4) · [终渲](final/tifa.mp4) |
| 强尼·银手 | 6.50 秒 | DeepSeek Flash 驱动的人脸重建，墨镜后的眼部细节 | [同步对比](compare/johnny.mp4) · [白模](clay/johnny.mp4) · [终渲](final/johnny.mp4) |
| 里昂 | 6.50 秒 | 皮衣肩线、袖窿、接缝和羊羔毛 | [同步对比](compare/leon.mp4) · [白模](clay/leon.mp4) · [终渲](final/leon.mp4) |

杰米的对比视频为 2304 × 648、30 fps，其余四组为 1600 × 800、24 fps。只有杰米的对比版和终渲版带音效，白模和网页动图均为静音。

这些案例经过多轮人工指导和渲染复核，使用了参考素材、基础资产和外部软件。仓库提供通用制作工具和成片，单个角色的制作工程、参考录屏和部分外部依赖需另行准备。DeepSeek Flash 的署名范围为强尼的人脸重建。详见[素材和许可说明](NOTES.md#credits)。
