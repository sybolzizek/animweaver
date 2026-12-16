import numpy as np
from operators.surface_edit.residual_router import (
    image_bands,
    project_evidence,
    route_surface,
)

im = np.arange(256).reshape(16, 16)
np.testing.assert_allclose(sum(image_bands(im).values()), np.log(im + 4))
for key, value in image_bands(np.ones((20, 20)) * 50).items():
    if key != "base":
        assert np.max(abs(value)) < 1e-10
p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
f = np.array([[0, 1, 2]])
norm = np.tile([0.0, 0.0, 1.0], (3, 1))
e = project_evidence(3, f, np.ones((1, 3)) / 3, np.array([-0.1]), norm[None] / 3, norm)


def fit(view):
    return route_surface(p, f, [e, view], scale=0.2, limit=0.2)


np.testing.assert_allclose(fit(e)["delta"], 0.2)
assert not fit(e * [-1, 1, 1])["accepted"].any()
assert not fit(e * 0)["accepted"].any()
assert not fit(e * np.array([[0], [1], [1]]))["accepted"][0]
print("routing passed")
