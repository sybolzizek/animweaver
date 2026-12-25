"""Blender regression for in-memory skin, cloth and groom contact."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.garment_motion import fit_layers


def plane(radius, z):
    xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * radius
    return np.column_stack((xy, np.broadcast_to(z, 4)))


faces = np.array([[0, 1, 2], [0, 2, 3]])
body = plane(0.3, 0.0)
shirt = plane(0.22, [-0.018, -0.012, 0.004, -0.006])
jacket = plane(0.18, [-0.019, -0.014, -0.01, -0.007])
hair = np.array(
    [
        [[-0.10, 0, 0.035], [-0.05, 0, 0.02], [0.0, 0, -0.016], [0.05, 0, -0.017]],
        [
            [0.196, -0.08, 0.02],
            [0.196, -0.04, 0.01],
            [0.196, 0, 0.0],
            [0.196, 0.04, -0.008],
        ],
    ]
)
layers = [
    dict(name="shirt", points=shirt, faces=faces, rest=plane(0.22, 0)),
    dict(name="jacket", points=jacket, faces=faces),
    dict(kind="hair", name="guides", points=hair, colliders=["jacket"]),
]
original = [v.copy() for v in (body, shirt, jacket, hair)]
out, report = fit_layers(body, faces, layers)
json.dumps(report, allow_nan=False)
assert all(np.array_equal(x, y) for x, y in zip(original, (body, shirt, jacket, hair)))
assert np.array_equal(out["guides"][:, 0], hair[:, 0])
assert np.array_equal(out["guides"][1], hair[1]), "open hem extended into space"
assert out["shirt"][:, 2].min() >= 0.003 - 1e-6
assert out["jacket"][:, 2].min() >= 0.006 - 1e-6
assert out["guides"][0, :, 2].min() >= 0.009 - 1e-6
metrics = report["layers"]
assert metrics["shirt"]["frames"][0]["before"]["body"]["triangle_pairs"] > 0
for item in metrics.values():
    frame = item["frames"][0]
    assert any(sample["penetrations"] for sample in frame["before"].values())
    assert frame["peak_shift"] <= 0.030001
    assert frame["strain_after"]["max_stretch"] < 0.05
    for sample in frame["after"].values():
        assert not sample["triangle_pairs"] and not sample["gap_violations"], sample

# A moving, pinned hair surface and uniform guides retain their roots. Lag is
# evaluated before contact and can be disabled for pre-simulated animation.
travel = np.array([0.0, 0.012, 0.009])[:, None, None] * np.array([1, 0, 0])
motion = [
    dict(
        name="locks",
        kind="hair",
        points=plane(0.08, [0.032, 0.032, -0.003, -0.003]) + travel,
        faces=faces,
        pins=[0, 1],
    ),
    dict(name="curves", kind="hair", points=hair[None] + travel[:, None]),
]
moving, log = fit_layers(body + travel, faces, motion)
still, _ = fit_layers(body + travel, faces, motion, inertia=0)
assert np.array_equal(moving["locks"][:, :2], motion[0]["points"][:, :2])
assert np.array_equal(moving["curves"][:, :, 0], motion[1]["points"][:, :, 0])
for name in moving:
    assert np.array_equal(moving[name][0], still[name][0])
    assert not np.allclose(moving[name][1], still[name][1])
    assert moving[name][..., 2].min() >= 0.003 - 1e-6
    assert len(log["layers"][name]["frames"]) == 3

# Infeasible contact stays visible, without exceeding the movement budget.
deep = plane(0.1, -0.029)
clamped, log = fit_layers(
    body, faces, [dict(name="cuff", points=deep, faces=faces, pins=[0])]
)
frame = log["layers"]["cuff"]["frames"][0]
assert frame["after"]["body"]["pinned_violations"] == 1
assert frame["after"]["body"]["gap_violations"] == 4
assert frame["limited"] == 3 and frame["peak_shift"] <= 0.030001
assert np.array_equal(clamped["cuff"][0], deep[0])

# Both knots are beyond the open rim. Only the segment between them clips.
bridge = np.array([[[-0.075, 0, -0.004], [0.075, 0, -0.004]]])
lifted, log = fit_layers(
    plane(0.02, 0),
    faces,
    [dict(name="bridge", kind="hair", points=bridge)],
)
frame = log["layers"]["bridge"]["frames"][0]
assert frame["before"]["body"]["penetrations"] == 0
assert frame["before"]["body"]["midpoint_penetrations"] == 1
assert frame["after"]["body"]["midpoint_gap_violations"] == 0
assert np.array_equal(lifted["bridge"][0, 0], bridge[0, 0])

# A small raised patch crosses the centre of one coarse panel, away from
# any panel vertex. The panel ends up clear of the patch and its flanks.
patch = np.vstack([plane(0.035, -0.01), plane(0.012, 0.007)])
flanks = []
for i in range(4):
    j = (i + 1) % 4
    flanks.extend([[i, j, 4 + i], [j, 4 + j, 4 + i]])
panel = [[-0.10, -0.08, 0.0], [0.10, -0.08, 0.0], [0, 0.16, 0.0]]
lifted, log = fit_layers(
    patch,
    np.vstack([flanks, faces + 4]),
    [dict(name="panel", points=panel, faces=[[0, 1, 2]])],
)
frame = log["layers"]["panel"]["frames"][0]
assert frame["before"]["body"]["triangle_pairs"] > 0
assert frame["after"]["body"]["triangle_pairs"] == 0
assert lifted["panel"][:, 2].min() >= 0.01 - 1e-6

# Rest lengths control stretch even without a support in the search radius.
rest = plane(0.025, 0.1)
strained = rest * [1.3, 1, 1]
relaxed, log = fit_layers(
    body,
    faces,
    [dict(name="trim", points=strained, rest=rest, faces=faces, stretch=0.04)],
)
frame = log["layers"]["trim"]["frames"][0]
assert np.isclose(frame["strain_before"]["max_stretch"], 0.3)
assert frame["strain_after"]["max_stretch"] < 0.05
assert frame["after"]["body"]["min_gap"] is None

# A 21 mm clearance lift beside fixed roots on a 2 mm ribbon would pull
# the first free row to more than ten times its rest length. The opposite
# ribbon is independently feasible and must retain its full correction.
short = plane(0.001, -0.018)
safe = plane(0.04, -0.002) + [0.1, 0, 0]
cards = np.vstack([short, safe])
card_faces = np.vstack([faces, faces + 4])
kept, log = fit_layers(
    body,
    faces,
    [dict(name="cards", kind="hair", points=cards, faces=card_faces, pins=[0, 1])],
)
frame = log["layers"]["cards"]["frames"][0]
assert frame["strain_limited"] == 2
assert frame["strain_after"]["max_stretch"] <= 0.035001
assert frame["strain_after"]["max_compression"] <= 0.035001
assert frame["after"]["body"]["penetrations"] == 4
assert frame["after"]["body"]["pinned_violations"] == 2
assert np.array_equal(kept["cards"][:2], cards[:2])
assert np.allclose(kept["cards"][4:], safe + [0, 0, 0.005])
u, v, w = kept["cards"][card_faces].transpose(1, 0, 2)
assert (np.cross(v - u, w - u)[:, 2] > 0).all()
print("Layer contact, strain, open hems, pins and inertia passed")
