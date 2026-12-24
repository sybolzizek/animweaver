"""Run with the Blender entry to check exposed and hidden self-contact."""

import numpy as np
from operators.contact_audit import fold_exposure

p = np.array(
    [
        [-0.5, -0.5, -2],
        [0.5, -0.5, -2],
        [0.0, 0.5, -2],
        [-0.3, 0.0, -2.3],
        [0.3, 0.0, -1.7],
        [0.1, 0.0, -2.3],
        [-0.9, -0.9, -1],
        [0.9, -0.9, -1],
        [0, 0.9, -1],
    ]
)
tri = np.arange(9).reshape(3, 3)
mask = np.arange(9) < 6
matrix = np.eye(4)
matrix[3] = [0, 0, -1, 0]
exposed = fold_exposure(p, tri[:2], mask, matrix)
assert exposed["pairs"] == exposed["exposed"] == 1 and exposed["projected_px"] > 0, (
    exposed
)
blocked = fold_exposure(p, tri, mask, matrix)
assert blocked["pairs"] == 1 and blocked["exposed"] == 0, blocked
external = fold_exposure(p + [4.0, 0.0, 0.0], tri[:2], mask, matrix)
assert external["pairs"] == 1 and external["exposed"] == 0, external
empty = fold_exposure(p, tri, np.zeros(len(p), bool), matrix)
assert not empty["pairs"]
print("Camera-space fold checks passed")
