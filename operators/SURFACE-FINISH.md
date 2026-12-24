# 表面精修

参考驱动的几何、材质和渲染选型见 [跨资产复用调查](ASSET-RESEARCH.md)。

在 operators.surface_finish 中按需取用。几何用物体局部单位，涉及人体和布料时统一到米制世界坐标。先在副本上处理拓扑，再绑定。首帧约定为静态造型姿态。

## 静态与硬表面

- refine_static 按局部边长分批细分。voxel=True 调用 Blender 原生体素重建，适合闭合实体，会改变拓扑和属性。不要对已绑定或需要保留 UV 的资产使用体素重建。
- fair 做正负两次拉普拉斯滤波。weight 逐点控制影响，sharp 用弧度保护特征。volume=True 只对单个闭合、无固定点的壳做整体体积补偿。
- profile 把距离场转成有符号截面。sculpt 叠加多层位移并限制三角形翻转，返回实际位移和受限量。曲线距离可用 surface_fields.edge_distance。几何保护不检测远处三角形互穿。
- edge_finish 接受统一半径或逐点半径，边取端点最小值。extend_base 只延长平底构件至已知水平支撑面，不自动推断地形。
- finish.finish 可加 relief=(频率, 高度)、rest_attribute 和 tint_attribute。用 surface_fields.publish 发布基准位置和遮罩，避免空间纹理在运动时滑动。softbox 的位置和目标为世界坐标。

## 动态

```python
from operators import surface_finish as sf

def art(x, f, charts):
    return sf.sculpt(x, f, {"padding": 0.002})[0]

# Python with SciPy. Input from sewn_project.solve.
high, faces, uv, charts = sf.render_cache(pattern, cache, index, n=3, sculpt_fn=art)
# In Blender, before attaching trim
high, report = sf.contact_finish(high, faces, skin, tri, thickness=.003)
# After modifiers and animation keys are attached
hits = sf.audit_layers(scene, body_object, garment_objects, range(1, 50))
```

render_cache 对共享缝边使用相同细分索引。纸样压缩细节由 depth 控制。首帧雕刻差值通过 surface_edit.transfer_detail 在局部旋转坐标系内迁移。若输入第一帧已经有动作，应先插入试穿姿态。直接跳入大幅动作会导致接触失稳。

contact_finish 逐帧调用已有 resolve_crossings，只有相交对数下降时才采纳，不能保证时间连续、完全外置或消除夹层穿插。修正后需重新附着饰件。audit_layers 对当前 Blender 场景的求值网格进行世界坐标 BVH 检查，按帧、对象记录相交面片对数。相交对数不是穿透深度，不能跨不同网格密度比较。
