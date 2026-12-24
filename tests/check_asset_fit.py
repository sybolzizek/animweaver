"""Run from source root with python -m tests.check_asset_fit [comparison.png]."""

import sys
import numpy as np
import mitsuba as mi
from operators.surface_edit.path_fit import mesh_object, skin_layer, path_fit
from operators.surface_edit.render_gate import choose_render
from operators.freeform import sheet

mi.set_variant("cuda_ad_rgb")
u, v = np.mgrid[-1:1:17j, -1:1:17j]
p, q, _ = sheet(np.stack([u, v, 0.27 * (1 - u * u) * (1 - v * v)], -1))
f = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
uv = (p[:, :2] + 1) / 2


def layer(c):
    return np.tile(np.float32(c), (16, 16, 1))


fields = dict(
    color=layer([0.36, 0.17, 0.07]),
    specular=layer(0.05),
    alpha=layer(0.23),
    normal=layer([0.5, 0.5, 1]),
)


def scene(color):
    return mi.load_dict(
        dict(
            type="scene",
            panel=mesh_object(mi, p, f, uv, skin_layer(mi, dict(fields, color=color))),
            env=dict(type="constant", radiance=0.2),
            light=dict(type="point", position=[0, 1, 2], intensity=6),
        )
    )


cams = [
    mi.load_dict(
        dict(
            type="perspective",
            to_world=mi.ScalarTransform4f.look_at(
                origin=[x, 0, 3], target=[0, 0, 0], up=[0, 1, 0]
            ),
            fov=47,
            film=dict(type="hdrfilm", width=96, height=96, sample_border=True),
        )
    )
    for x in (-1, 1, 0.18)
]


def render(s):
    return [
        np.array(
            mi.render(
                s,
                integrator=mi.load_dict(dict(type="path", max_depth=4)),
                sensor=c,
                spp=32,
                seed=43 + i,
            )
        )
        for i, c in enumerate(cams)
    ]


target = fields["color"].copy()
target[:, :8] *= [1.27, 0.78, 1.1]
target[:, 8:] *= [0.73, 1.25, 0.94]
ref = render(scene(target))
s = scene(fields["color"])
before = render(s)
views = [(cams[i], ref[i], np.ones((96, 96))) for i in range(2)]
result, _ = path_fit(
    mi,
    s,
    views,
    fields,
    np.zeros_like(p),
    uv,
    shape="panel",
    target_mode="linear",
    phases=[(9, ("material",))],
    spp=12,
)
after = render(s)


def scores(images):
    return {
        i: {"rgb": float(np.mean(abs(a - b)))}
        for i, (a, b) in enumerate(zip(images, ref))
    }


metrics = dict(initial=scores(before), fit=scores(after))
print(metrics)
assert (
    choose_render(metrics)[0] == "fit"
    and metrics["fit"][2]["rgb"] < metrics["initial"][2]["rgb"]
)
if len(sys.argv) > 1:
    from PIL import Image

    Image.fromarray(
        (
            np.clip(np.vstack([np.hstack(t) for t in zip(ref, before, after)]), 0, 1)
            ** (1 / 2.2)
            * 255
        ).astype("uint8")
    ).save(sys.argv[1])
