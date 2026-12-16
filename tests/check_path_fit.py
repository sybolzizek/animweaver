import mitsuba as mi
import numpy as np
from operators.surface_edit.path_fit import mesh_object, skin_layer, path_fit, uv_matrix

mi.set_variant("cuda_ad_rgb")


def layer(v):
    return np.tile(np.float32(v), (8, 8, 1))


fields = dict(
    color=layer([0.36, 0.18, 0.1]),
    specular=layer(0.05),
    alpha=layer(0.23),
    normal=layer([0.5, 0.5, 1]),
)
p = np.array([[-1.0, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
uv = (p[:, :2] + 1) * 0.5
f = np.array([[0, 1, 2], [0, 2, 3]])
assert np.allclose(uv_matrix(uv, 8, 8) @ np.arange(64), [0, 7, 63, 56])
mesh = mesh_object(mi, p, f, uv, skin_layer(mi, fields))
T = mi.ScalarTransform4f
cam = mi.load_dict(
    dict(
        type="perspective",
        to_world=T.look_at(origin=[0, 0, 3], target=[0, 0, 0], up=[0, 1, 0]),
        fov=45,
        film=dict(type="hdrfilm", width=48, height=48, sample_border=True),
    )
)
scene = mi.load_dict(
    dict(
        type="scene",
        head=mesh,
        env=dict(type="constant"),
        light=dict(type="point", position=[0, 1, 2], intensity=4),
    )
)

a, h = path_fit(
    mi,
    scene,
    [(cam, np.full((48, 48, 3), 0.25), np.ones((48, 48)))],
    fields,
    np.tile([0.0, 0.0, 1.0], (4, 1)),
    uv,
    iterations=2,
    spp=4,
)
assert a["color"].mean() > fields["color"].mean()
# Rebuild to make the initial state explicit for the geometry-only phase.
mesh = mesh_object(mi, p, f, uv, skin_layer(mi, fields))
scene = mi.load_dict(
    dict(
        type="scene",
        head=mesh,
        env=dict(type="constant"),
        light=dict(type="point", position=[0, 1, 2], intensity=4),
    )
)
key = "light.intensity.value"
before = np.array(mi.traverse(scene)[key]).copy()
args = (
    mi,
    scene,
    [(cam, np.full((48, 48, 3), 0.25), np.ones((48, 48)))],
    fields,
    np.tile([0.0, 0.0, 1.0], (4, 1)),
    uv,
)
frozen, _ = path_fit(*args, phases=[(2, ("geometry",))], lights=[key], spp=4)
for name, value in fields.items():
    np.testing.assert_array_equal(frozen[name], value)
np.testing.assert_array_equal(frozen["light0"], before)
assert np.any(frozen["height"])
_, history = path_fit(
    *args,
    phases=[
        (1, ("geometry",)),
        (1, ("material", "light")),
        (1, ("geometry", "material", "light")),
    ],
    lights=[key],
    spp=4,
)
assert len(history) == 3
