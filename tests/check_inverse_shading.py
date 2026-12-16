import numpy as np
from operators.surface_edit.inverse_shading import fit_shading

n = 50
p = np.zeros((n, 3))
p[:, 0] = np.linspace(-0.15, 0.15, n)
z = np.tile([0.0, 0.0, 1.0], (n, 1))
d = np.zeros((n, 3, 1))
d[:, 0, 0] = p[:, 0]
r = fit_shading(
    dict(
        p=p,
        n=z,
        view=z,
        base=p * 0,
        target=0.1 + p * 0.4,
        dp=d * 0.01,
        dn=d,
        image_jacobian=d,
        weight=np.ones(n),
    ),
    [([0.3, 0.1, 0.5], 0.4)],
)
print(r)
assert r["loss"][0] > r["loss"][1] > r["loss"][2]
