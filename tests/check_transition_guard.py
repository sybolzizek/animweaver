"""Run on a posed, welded skin with stable topology. Never save the input."""

import sys
import bpy
import numpy as np
from operators import skin_guard, asset_guard


def analyze(obj):
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    n = len(obj.data.vertices)
    assert len(ev.data.vertices) == n
    pocket = np.empty(n, "f")
    obj.data.attributes["Socket blend"].data.foreach_get("value", pocket)
    tri = np.empty((len(obj.data.loop_triangles), 3), "i")
    obj.data.loop_triangles.foreach_get("vertices", tri.ravel())
    sel = tri[pocket[tri].max(1) > 0.025]
    assert len(sel)

    def area(me):
        v = np.empty((n, 3), "f")
        me.vertices.foreach_get("co", v.ravel())
        a, b, c = v[sel].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    normal = area(obj.data)
    now = area(ev.data)
    dot = np.sum(normal * now, axis=1)
    a = np.linalg.norm(normal, axis=1)
    if 0 < (dot < 0).sum() < 60:
        bad = np.unique(sel[dot < 0])
        loc = np.array([obj.data.vertices[int(i)].co[:] for i in bad])
        vals = {
            g.name: np.array(
                [
                    next(
                        (
                            w.weight
                            for w in obj.data.vertices[int(i)].groups
                            if w.group == g.index
                        ),
                        0.0,
                    )
                    for i in bad
                ]
            )
            for g in obj.vertex_groups
            if g.name in ("Torso", "Jaw", "Neck")
        }
        print(
            "Inversion extent",
            loc.min(0),
            loc.max(0),
            {k: (float(w.min()), float(w.max())) for k, w in vals.items()},
        )
    return dict(
        inverted=int(np.count_nonzero(dot < 0)),
        tested=len(dot),
        area_pct=float(100 * a[dot < 0].sum() / a.sum()),
    )


def run(obj):
    before = analyze(obj)
    state = asset_guard.snapshot(obj)

    def totals():
        indices = {obj.vertex_groups[k].index for k in ["Neck", "Torso"]}
        return np.array(
            [
                sum(g.weight for g in v.groups if g.group in indices)
                for v in obj.data.vertices
            ]
        )

    base = totals()
    n = skin_guard.transition_guard(obj)
    after = analyze(obj)
    np.testing.assert_allclose(base, totals(), atol=1.0e-6)
    asset_guard.require_unchanged(state, obj)
    print("Neck transition", before, after, "affected", n, flush=True)
    assert after["area_pct"] <= before["area_pct"]
    correction = skin_guard.seam_corrective(obj)
    final = analyze(obj)
    assert final["inverted"] <= after["inverted"]
    print("Optional relief", correction, "final", final)
    return dict(
        before=before, after=after, weights=n, correction=correction, final=final
    )


if __name__ == "__main__":
    run(bpy.context.scene.objects[sys.argv[sys.argv.index("--") + 1]])
